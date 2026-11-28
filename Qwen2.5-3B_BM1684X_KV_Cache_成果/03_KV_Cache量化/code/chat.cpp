//===----------------------------------------------------------------------===//
//
// Copyright (C) 2025 Sophgo Technologies Inc.  All rights reserved.
//
// TPU-MLIR is licensed under the 2-Clause BSD License except for the
// third-party components.
//
//===----------------------------------------------------------------------===//
//
// 适配"36层合并 block" bmodel 的推理代码（PPL 评估补丁版 + k8pc INT8 KV 量化缓存版）
//
// 相比定制版 chat.cpp 的改动：
//   1. 新增 forward_first_logits(tokens) —— 跑完 prefill + lm_head 后，
//      把完整 logits（vocab_size 维）从设备内存拷回主机并返回，
//      供 PPL 评估使用。不改变任何原有推理逻辑。
//   2. k8pc 支持（INT8 per-channel KV 量化缓存）：
//      - prefill_block 额外输出 scale_k/scale_v（FP32, [128] per-channel）
//      - decode_block 额外输入 history INT8 + scale 输入
//      - prefill 后把 scale 从 prefill 输出 d2d 拷到 decode 输入（此后全程固定）
//      - 缓存按 INT8 字节数计算偏移（kv_bytes = 每 token 缓存字节数）
//
//===----------------------------------------------------------------------===//

#include "bmruntime_interface.h"
#include "memory.h"
#include <algorithm>
#include <assert.h>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <getopt.h>
#include <inttypes.h>
#include <iostream>
#include <numeric>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <random>
#include <stdio.h>
#include <vector>

static void print_devmem_info(bm_handle_t &bm_handle) {
  bm_dev_stat_t stat;
  auto ret = bm_get_stat(bm_handle, &stat);
  if (ret != BM_SUCCESS) {
    std::cerr << "Failed to get device status" << std::endl;
    return;
  }
  std::cout << "DevMem: " << stat.mem_used << "/" << stat.mem_total << " MB"
            << std::endl;
}

//===------------------------------------------------------------===//
// Empty Func
//===------------------------------------------------------------===//
void empty(bm_handle_t &bm_handle, bm_device_mem_t &mem) {
  int value = 0;
  auto ret = bm_memset_device_ext(bm_handle, &value, 1, mem);
  assert(BM_SUCCESS == ret);
}

void empty_net(bm_handle_t &bm_handle, const bm_net_info_t *net,
               int stage_idx = 0) {
  for (int i = 0; i < net->input_num; i++) {
    empty(bm_handle, net->stages[stage_idx].input_mems[i]);
  }
  for (int i = 0; i < net->output_num; i++) {
    empty(bm_handle, net->stages[stage_idx].output_mems[i]);
  }
}

class Qwen {
public:
  void init(const std::vector<int> &devid, std::string model_path);
  void deinit();
  int forward_first(std::vector<int> &tokens);
  int forward_next();
  // [PPL 补丁] 返回最后一个 token 的完整 logits
  std::vector<float> forward_first_logits(std::vector<int> &tokens);
  // [k8pc 生成] 返回当前 decode 步的完整 logits（host 端 argmax 用，绕过 greedy_head）
  std::vector<float> forward_next_logits();
  // [k8pc 生成] 记录生成 token（host 端 argmax 后调用，推进 token_length）
  void push_token(int token);
  std::mt19937 sgen;
  Qwen() : sgen(std::random_device()()){};

private:
  void net_launch(const bm_net_info_t *net, int stage_idx = 0);
  inline void d2d(bm_device_mem_t &dst, bm_device_mem_t &src, int dstoff,
                  int srcoff, int size);

  void head_launch(const bm_net_info_t *net, bm_device_mem_t &logits_mem);
  int greedy_search(const bm_net_info_t *net, bm_device_mem_t &logits_mem);
  int penalty_sample(const bm_net_info_t *net, bm_device_mem_t &logits_mem);
  // [PPL 补丁] 公共的 prefill 前向（embedding + block + KV 拷贝 + lm_head）
  void run_prefill_to_lm(std::vector<int> &tokens);
  // [H2O] prefill 主体（embedding + block + KV/scale 拷贝），mask_h2o=true 时注意力只可见 h2o_keep
  void run_prefill(std::vector<int> &tokens, bool mask_h2o);
  // [H2O] 把最后一个 token 的 hidden 送入 lm_head
  void run_lm_for_last_token();
  // [H2O] 两遍 prefill：全 mask 打分选保留集，再用 H2O mask 重跑出 logits
  void run_prefill_to_lm_h2o(std::vector<int> &tokens);
  // [H2O] 从 decode 输入缓存计算每个 token 的 KV 幅度分数
  void h2o_score_from_cache();
  // [H2O] 选保留集 {0} ∪ recent ∪ heavy（与 4090 select_heavy_hitters 一致）
  void h2o_select(int seq);
  float bf16_to_f32(uint16_t v);

public:
  int hidden_bytes;
  int kv_bytes;
  int token_length;
  int SEQLEN;
  int num_layers;
  std::vector<int> visited_tokens;

  float temperature;
  float top_p;
  float repeat_penalty;
  int repeat_last_n;
  std::string generation_mode;
  // [PPL] lm_head 是否只输出 top-1（k8pc 用完整 lm_head，恒为 false；供 eval 脚本查询）
  bool lmhead_with_topk = false;
  // [H2O] token 级驱逐（不改 bmodel）：prefill 后按 KV 幅度选 heavy+recent+位置0，
  //        prefill 第二遍与 decode 均用掩码只保留选中位置。
  //        注意：固定 bmodel 不导出 attention 权重，heavy 分数用 KV 幅度代理
  //        （score[t] = Σ_l Σ_hd |k|+|v|，k8pc 按 per-channel scale 反量化）。
  bool h2o = false;
  float h2o_heavy_budget = 0.10f;   // heavy 占比（与 4090 h20 = heavy0.1+recent0.1 对应）
  float h2o_recent_budget = 0.10f;  // recent 占比
  bool h2o_debug = false;
  int h2o_keep_count = 0;
  std::vector<float> h2o_importance;

private:
  std::vector<bm_handle_t> handles;
  bm_handle_t bm_handle;
  void *p_bmrt;
  const bm_net_info_t *net_embed, *net_embed_cache;
  const bm_net_info_t *net_prefill_block, *net_decode_block;
  const bm_net_info_t *net_lm, *net_greedy_head, *net_penalty_sample_head;
  uint16_t mask_value;
  // [k8pc] INT8 KV 量化缓存模式开关（prefill 输出 scale / decode 输入 scale）
  bool k8pc = false;
  // [k8pc] decode 输入里 scale_k 的起始索引（k8pc: 3 + 36*2 = 75）
  int decode_scale_in_base = 0;
  // [k8pc] prefill 输出里 scale_k 的起始索引（k8pc: 1 + 36*2 = 73）
  int prefill_scale_out_base = 0;
  // [H2O] 保留位置集合（SEQLEN 长，true=保留）；由 h2o_select 在 prefill 后填充
  std::vector<bool> h2o_keep;
};

void Qwen::d2d(bm_device_mem_t &dst, bm_device_mem_t &src, int dstoff,
               int srcoff, int size) {
  bm_memcpy_d2d_byte(bm_handle, dst, dstoff, src, srcoff, size);
}

void Qwen::init(const std::vector<int> &devices, std::string model_path) {

  std::cout << "Device [ ";
  for (auto d : devices) {
    std::cout << d << " ";
  }
  std::cout << "] loading ....\n";
  for (auto d : devices) {
    bm_handle_t h;
    bm_status_t status = bm_dev_request(&h, d);
    assert(BM_SUCCESS == status);
    handles.push_back(h);
  }
  bm_handle = handles[0];

#ifdef SOC_TARGET
  p_bmrt = bmrt_create(handles[0]);
#else
  p_bmrt = bmrt_create_ex(handles.data(), handles.size());
#endif
  assert(NULL != p_bmrt);
  bmrt_set_flags(p_bmrt, BM_RUNTIME_SHARE_MEM);
  printf("Model[%s] loading ....\n", model_path.c_str());
  bool ret = false;
  ret = bmrt_load_bmodel(p_bmrt, model_path.c_str());
  assert(true == ret);
  printf("Done!\n");
  print_devmem_info(handles[0]);

  net_embed = bmrt_get_network_info(p_bmrt, "embedding");
  net_embed_cache = bmrt_get_network_info(p_bmrt, "embedding_cache");
  net_lm = bmrt_get_network_info(p_bmrt, "lm_head");
  net_greedy_head = bmrt_get_network_info(p_bmrt, "greedy_head");
  net_penalty_sample_head =
      bmrt_get_network_info(p_bmrt, "penalty_sample_head");
  net_prefill_block = bmrt_get_network_info(p_bmrt, "prefill_block");
  net_decode_block = bmrt_get_network_info(p_bmrt, "decode_block");
  assert(net_prefill_block && net_decode_block && net_embed && net_lm);

  // [k8pc] 依据 decode 输入数量判断模式：
  //   BF16 伪量化版（k4pc/旧版）: decode 输入 75（2 + 36*2），prefill 输出 73（1 + 36*2）
  //   INT8 量化缓存版（k8pc）:      decode 输入 147（75 + 72 scale），prefill 输出 145（73 + 72 scale）
  if (net_decode_block->input_num == 75 && net_prefill_block->output_num == 73) {
    k8pc = false;
    printf("[mode] k4pc/BF16 伪量化 KV cache\n");
    // [diag] k4pc 模式 scale 检查（若存在 scale 输出）
    if (net_prefill_block->output_num >= 73 && net_decode_block->input_num >= 75) {
      printf("[diag k4pc] prefill scale_k size=%u dtype=%d, decode scale_k size=%u dtype=%d\n",
           bm_mem_get_device_size(net_prefill_block->stages[0].output_mems[73]),
           net_prefill_block->output_dtypes[73],
           bm_mem_get_device_size(net_decode_block->stages[0].input_mems[75]),
           net_decode_block->input_dtypes[75]);
    auto &dk4 = net_decode_block->stages[0].output_mems[1];
    auto &dk4_s = net_decode_block->stages[0].output_shapes[1];
    printf("[diag k4pc decode out] past_k[0] size=%u shape=[", bm_mem_get_device_size(dk4));
    for (int d = 0; d < dk4_s.num_dims; d++) printf("%d ", dk4_s.dims[d]);
    printf("]\n");
    }
  } else if (net_decode_block->input_num == 147 &&
             net_prefill_block->output_num == 145) {
    k8pc = true;
    decode_scale_in_base = 3 + 36 * 2;   // history_k/v 之后
    prefill_scale_out_base = 1 + 36 * 2; // past_k/past_v 之后
    printf("[mode] k8pc INT8 量化 KV cache（含 per-channel scale）\n");
    // [diag] 打印关键张量 shape/size，核对 prefill 输出与 decode 输入布局
    for (int i = 0; i < 2; i++) {
      auto &pk = net_prefill_block->stages[0].output_mems[1 + i];
      auto &pv = net_prefill_block->stages[0].output_mems[1 + num_layers + i];
      auto &psk = net_prefill_block->stages[0].output_mems[prefill_scale_out_base + i];
      auto &psv = net_prefill_block->stages[0]
                      .output_mems[prefill_scale_out_base + num_layers + i];
      auto &pk_s = net_prefill_block->stages[0].output_shapes[1 + i];
      auto &psk_s = net_prefill_block->stages[0].output_shapes[prefill_scale_out_base + i];
      printf("[diag prefill out] past_k[%d] size=%u shape=[", i,
             bm_mem_get_device_size(pk));
      for (int d = 0; d < pk_s.num_dims; d++) printf("%d ", pk_s.dims[d]);
      printf("] past_v[%d] size=%u | scale_k[%d] size=%u shape=[", i,
             bm_mem_get_device_size(pv), i, bm_mem_get_device_size(psk));
      for (int d = 0; d < psk_s.num_dims; d++) printf("%d ", psk_s.dims[d]);
      printf("] scale_v[%d] size=%u\n", i, bm_mem_get_device_size(psv));
    }
    printf("[diag dtype] prefill scale_k dtype=%d (BM_FLOAT32=%d F16=%d BF16=%d), "
           "decode scale_k dtype=%d\n",
           net_prefill_block->output_dtypes[prefill_scale_out_base], BM_FLOAT32,
           BM_FLOAT16, BM_BFLOAT16,
           net_decode_block->input_dtypes[decode_scale_in_base]);
    for (int i = 0; i < 2; i++) {
      auto &hk = net_decode_block->stages[0].input_mems[3 + i];
      auto &hv = net_decode_block->stages[0].input_mems[3 + num_layers + i];
      auto &hsk = net_decode_block->stages[0].input_mems[decode_scale_in_base + i];
      auto &hsv = net_decode_block->stages[0]
                      .input_mems[decode_scale_in_base + num_layers + i];
      auto &hk_s = net_decode_block->stages[0].input_shapes[3 + i];
      auto &hsk_s = net_decode_block->stages[0].input_shapes[decode_scale_in_base + i];
      printf("[diag decode in ] hist_k[%d] size=%u shape=[", i,
             bm_mem_get_device_size(hk));
      for (int d = 0; d < hk_s.num_dims; d++) printf("%d ", hk_s.dims[d]);
      printf("] hist_v[%d] size=%u | scale_k[%d] size=%u shape=[", i,
             bm_mem_get_device_size(hv), i, bm_mem_get_device_size(hsk));
      for (int d = 0; d < hsk_s.num_dims; d++) printf("%d ", hsk_s.dims[d]);
      printf("] scale_v[%d] size=%u\n", i, bm_mem_get_device_size(hsv));
    }
  } else {
    std::cerr << "\nError: unexpected net signature: decode_in="
              << net_decode_block->input_num
              << ", prefill_out=" << net_prefill_block->output_num << "\n";
    throw std::runtime_error("Unexpected bmodel signature");
  }
  assert(net_prefill_block->input_num == 2);

  num_layers = (net_prefill_block->output_num - (k8pc ? 72 : 0) - 1) / 2;
  assert(num_layers == 36);

  SEQLEN = net_embed->stages[0].input_shapes[0].dims[1];
  visited_tokens.resize(SEQLEN);

  hidden_bytes = bm_mem_get_device_size(
                     net_prefill_block->stages[0].output_mems[0]) /
                 SEQLEN;
  // [k8pc] kv_bytes 直接按 decode 输入缓存张量的每 token 字节数：
  //   INT8: 2 heads * 128 dims * 1B = 256B/token/层
  //   BF16: 2 * 128 * 2B = 512B/token/层
  kv_bytes =
      bm_mem_get_device_size(net_decode_block->stages[0].input_mems[3]) /
      SEQLEN;
  printf("[debug] kv_bytes=%d (%s cache)\n", kv_bytes,
         k8pc ? "INT8" : "BF16");
  // [diag] decode 输出 past_k 实际 size（判断是否有 SEQLEN+1 个 slot）
  if (k8pc) {
    auto &dk = net_decode_block->stages[0].output_mems[1];
    auto &dk_s = net_decode_block->stages[0].output_shapes[1];
    printf("[diag decode out] past_k[0] size=%u shape=[", bm_mem_get_device_size(dk));
    for (int d = 0; d < dk_s.num_dims; d++) printf("%d ", dk_s.dims[d]);
    printf("]  (expect %u = SEQLEN*kv_bytes, %u = (SEQLEN+1)*kv_bytes)\n",
           SEQLEN * kv_bytes, (SEQLEN + 1) * kv_bytes);
  }

  if (net_embed_cache->output_dtypes[0] == BM_FLOAT16) {
    mask_value = 0xF0E2;
  } else if (net_embed_cache->output_dtypes[0] == BM_BFLOAT16) {
    mask_value = 0xC61C;
  } else {
    std::cerr << "\nError: Invalid attention dtype\n";
    throw std::runtime_error("Invalid attention dtype");
  }
}

void Qwen::deinit() {
  bmrt_destroy(p_bmrt);
  for (auto h : handles) {
    bm_dev_free(h);
  }
}

void Qwen::net_launch(const bm_net_info_t *net, int stage_idx) {
  std::vector<bm_tensor_t> in_tensors(net->input_num);
  std::vector<bm_tensor_t> out_tensors(net->output_num);

  for (int i = 0; i < net->input_num; i++) {
    bmrt_tensor_with_device(
        &in_tensors[i], net->stages[stage_idx].input_mems[i],
        net->input_dtypes[i], net->stages[stage_idx].input_shapes[i]);
  }
  for (int i = 0; i < net->output_num; i++) {
    bmrt_tensor_with_device(
        &out_tensors[i], net->stages[stage_idx].output_mems[i],
        net->output_dtypes[i], net->stages[stage_idx].output_shapes[i]);
  }
  auto ret = bmrt_launch_tensor_ex(p_bmrt, net->name, in_tensors.data(),
                                   net->input_num, out_tensors.data(),
                                   net->output_num, true, false);
  assert(ret);
}

void Qwen::head_launch(const bm_net_info_t *net, bm_device_mem_t &logits_mem) {
  std::vector<bm_tensor_t> in_tensors(net->input_num);
  std::vector<bm_tensor_t> out_tensors(net->output_num);

  bmrt_tensor_with_device(&in_tensors[0], logits_mem, net->input_dtypes[0],
                          net->stages[0].input_shapes[0]);
  for (int i = 1; i < net->input_num; i++) {
    bmrt_tensor_with_device(&in_tensors[i], net->stages[0].input_mems[i],
                            net->input_dtypes[i],
                            net->stages[0].input_shapes[i]);
  }
  for (int i = 0; i < net->output_num; i++) {
    bmrt_tensor_with_device(&out_tensors[i], net->stages[0].output_mems[i],
                            net->output_dtypes[i],
                            net->stages[0].output_shapes[i]);
  }
  auto ret = bmrt_launch_tensor_ex(p_bmrt, net->name, in_tensors.data(),
                                   net->input_num, out_tensors.data(),
                                   net->output_num, true, false);
  assert(ret);
}

int Qwen::greedy_search(const bm_net_info_t *net, bm_device_mem_t &logits_mem) {
  auto &out_mem = net->stages[0].output_mems[0];
  head_launch(net, logits_mem);
  int token = 0;
  bm_memcpy_d2s(bm_handle, (void *)&token, out_mem);
  return token;
}

int Qwen::penalty_sample(const bm_net_info_t *net,
                         bm_device_mem_t &logits_mem) {
  auto &in1_mem = net->stages[0].input_mems[1];
  auto &in2_mem = net->stages[0].input_mems[2];
  auto &in3_mem = net->stages[0].input_mems[3];
  auto &in4_mem = net->stages[0].input_mems[4];
  auto &out0_mem = net->stages[0].output_mems[0];
  auto &out1_mem = net->stages[0].output_mems[1];

  std::vector<int> generated_tokens(SEQLEN, visited_tokens[token_length - 1]);
  repeat_last_n = std::min(repeat_last_n, token_length);
  std::copy(visited_tokens.begin() + token_length - repeat_last_n,
            visited_tokens.begin() + token_length, generated_tokens.begin());
  bm_memcpy_s2d(bm_handle, in1_mem, (void *)generated_tokens.data());
  bm_memcpy_s2d(bm_handle, in2_mem, (void *)&top_p);
  bm_memcpy_s2d(bm_handle, in3_mem, (void *)&temperature);
  bm_memcpy_s2d(bm_handle, in4_mem, (void *)&repeat_penalty);

  head_launch(net, logits_mem);

  int candidate_num = net->stages[0].output_shapes[0].dims[1];
  std::vector<float> probs(candidate_num);
  bm_memcpy_d2s(bm_handle, probs.data(), out0_mem);
  std::vector<int> tokens(candidate_num);
  bm_memcpy_d2s(bm_handle, tokens.data(), out1_mem);

  std::discrete_distribution<> dist(probs.begin(), probs.end());
  return tokens[dist(sgen)];
}

// [PPL 补丁] 公共前向：embedding -> prefill_block -> KV 拷贝 -> lm_head
// 执行完后 lm_head 的输出（完整 logits）留在 net_lm 的输出设备内存中
void Qwen::run_prefill(std::vector<int> &tokens, bool mask_h2o) {
  std::vector<int> position_id(SEQLEN, 0);
  std::vector<uint16_t> attention_mask(SEQLEN * SEQLEN, mask_value);
  std::fill(visited_tokens.begin(), visited_tokens.end(), 0);
  std::copy(tokens.begin(), tokens.end(), visited_tokens.data());

  token_length = tokens.size();

  // [H2O] mask_h2o=true 时，只有 h2o_keep 中的位置对 query 可见（位置0 恒保留）
  for (int i = 0; i < token_length; i++) {
    for (int j = 0; j < SEQLEN; j++) {
      if (j <= i && (!mask_h2o || h2o_keep[j])) {
        attention_mask[i * SEQLEN + j] = 0;
      }
    }
  }
  empty_net(bm_handle, net_prefill_block);
  empty_net(bm_handle, net_decode_block);

  auto in_mem = net_embed->stages[0].input_mems[0];
  auto out_mem = net_embed->stages[0].output_mems[0];
  bm_memcpy_s2d_partial(bm_handle, in_mem, (void *)visited_tokens.data(),
                        token_length * sizeof(int));
  net_launch(net_embed);

  auto &blk_in0 = net_prefill_block->stages[0].input_mems[0];
  auto &blk_in1 = net_prefill_block->stages[0].input_mems[1];
  empty(bm_handle, blk_in0);
  d2d(blk_in0, out_mem, 0, 0, token_length * hidden_bytes);
  bm_memcpy_s2d(bm_handle, blk_in1, (void *)attention_mask.data());
  net_launch(net_prefill_block);

  for (int i = 0; i < num_layers; i++) {
    auto &prefill_past_k = net_prefill_block->stages[0].output_mems[1 + i];
    auto &prefill_past_v =
        net_prefill_block->stages[0].output_mems[1 + num_layers + i];
    auto &dec_hist_k = net_decode_block->stages[0].input_mems[3 + i];
    auto &dec_hist_v =
        net_decode_block->stages[0].input_mems[3 + num_layers + i];
    d2d(dec_hist_k, prefill_past_k, 0, 0, SEQLEN * kv_bytes);
    d2d(dec_hist_v, prefill_past_v, 0, 0, SEQLEN * kv_bytes);
  }

  // [k8pc] 把 prefill 算出的 per-channel scale 拷到 decode 输入（仅 prefill 后一次，之后固定）
  // prefill 输出 scale 为 BF16（被 --quant_output 量化，256B/层），decode 输入为 FP32（512B/层），
  // 需 BF16->FP32 转换后再写入，否则只拷一半，scale 错误导致反量化乱码。
  if (k8pc) {
    for (int i = 0; i < num_layers; i++) {
      auto &prefill_scale_k =
          net_prefill_block->stages[0].output_mems[prefill_scale_out_base + i];
      auto &prefill_scale_v = net_prefill_block->stages[0]
                                  .output_mems[prefill_scale_out_base + num_layers + i];
      auto &dec_scale_k =
          net_decode_block->stages[0].input_mems[decode_scale_in_base + i];
      auto &dec_scale_v = net_decode_block->stages[0]
                              .input_mems[decode_scale_in_base + num_layers + i];
      size_t pscale_bytes = bm_mem_get_device_size(prefill_scale_k);
      int n_scale = pscale_bytes / 2; // BF16 元素数
      std::vector<uint16_t> bf16_src(n_scale);
      std::vector<float> f32_dst(n_scale);
      bm_memcpy_d2s(bm_handle, bf16_src.data(), prefill_scale_k);
      for (int j = 0; j < n_scale; j++) {
        uint32_t bits = ((uint32_t)bf16_src[j]) << 16; // bf16 -> fp32 高 16 位
        float f;
        memcpy(&f, &bits, sizeof(f));
        f32_dst[j] = f;
      }
      bm_memcpy_s2d(bm_handle, dec_scale_k, f32_dst.data());
      bm_memcpy_d2s(bm_handle, bf16_src.data(), prefill_scale_v);
      for (int j = 0; j < n_scale; j++) {
        uint32_t bits = ((uint32_t)bf16_src[j]) << 16;
        float f;
        memcpy(&f, &bits, sizeof(f));
        f32_dst[j] = f;
      }
      bm_memcpy_s2d(bm_handle, dec_scale_v, f32_dst.data());
    }
  }

  auto &lm_in_mem = net_lm->stages[0].input_mems[0];
  auto &prefill_hidden = net_prefill_block->stages[0].output_mems[0];
  d2d(lm_in_mem, prefill_hidden, 0, (token_length - 1) * hidden_bytes,
      hidden_bytes);
  net_launch(net_lm);
}

void Qwen::run_lm_for_last_token() {
  auto &lm_in_mem = net_lm->stages[0].input_mems[0];
  auto &prefill_hidden = net_prefill_block->stages[0].output_mems[0];
  d2d(lm_in_mem, prefill_hidden, 0, (token_length - 1) * hidden_bytes,
      hidden_bytes);
  net_launch(net_lm);
}

void Qwen::run_prefill_to_lm(std::vector<int> &tokens) {
  run_prefill(tokens, false);
  run_lm_for_last_token();
}

// ===================== [H2O] token 级驱逐 =====================

float Qwen::bf16_to_f32(uint16_t v) {
  uint32_t bits = ((uint32_t)v) << 16; // bf16 -> fp32 高 16 位
  float f;
  memcpy(&f, &bits, sizeof(f));
  return f;
}

// [H2O] 从 decode 输入缓存（hist_k/hist_v + per-channel scale）计算每个 token 的 KV 幅度分数
//   score[t] = Σ_l Σ_{h,d} (|k_deq[l,t,h,d]| + |v_deq[l,t,h,d]|)
//   k8pc: INT8 缓存按 per-channel scale（128 dim）反量化；k4pc: BF16 直接取模
void Qwen::h2o_score_from_cache() {
  const int heads = 2, hdim = 128, per_token = heads * hdim;
  std::vector<float> imp(SEQLEN, 0.0f);
  for (int l = 0; l < num_layers; l++) {
    auto &hist_k = net_decode_block->stages[0].input_mems[3 + l];
    auto &hist_v = net_decode_block->stages[0].input_mems[3 + num_layers + l];
    if (k8pc) {
      std::vector<int8_t> kb(SEQLEN * per_token), vb(SEQLEN * per_token);
      std::vector<float> sk(128), sv(128);
      bm_memcpy_d2s(bm_handle, kb.data(), hist_k);
      bm_memcpy_d2s(bm_handle, vb.data(), hist_v);
      bm_memcpy_d2s(bm_handle, sk.data(),
                    net_decode_block->stages[0].input_mems[decode_scale_in_base + l]);
      bm_memcpy_d2s(bm_handle, sv.data(),
                    net_decode_block->stages[0].input_mems[decode_scale_in_base + num_layers + l]);
      for (int t = 0; t < SEQLEN; t++) {
        float s = 0.0f;
        for (int hd = 0; hd < per_token; hd++) {
          int d = hd & 127;
          s += fabsf((float)kb[t * per_token + hd] * sk[d]);
          s += fabsf((float)vb[t * per_token + hd] * sv[d]);
        }
        imp[t] += s;
      }
    } else {
      std::vector<uint16_t> kb(SEQLEN * per_token), vb(SEQLEN * per_token);
      bm_memcpy_d2s(bm_handle, kb.data(), hist_k);
      bm_memcpy_d2s(bm_handle, vb.data(), hist_v);
      for (int t = 0; t < SEQLEN; t++) {
        float s = 0.0f;
        for (int hd = 0; hd < per_token; hd++) {
          s += fabsf(bf16_to_f32(kb[t * per_token + hd]));
          s += fabsf(bf16_to_f32(vb[t * per_token + hd]));
        }
        imp[t] += s;
      }
    }
  }
  h2o_importance = imp;
}

// [H2O] 选择保留集合：{位置0} ∪ recent(末尾 recent_budget) ∪ heavy(分数 top heavy_budget)
// 与 4090 h2o_ppl2048.py 的 select_heavy_hitters 完全一致：
//   keep = {0} ∪ recent ∪ top(heavy_count-1) 个候选（候选排除 recent 与 位置0）
void Qwen::h2o_select(int seq) {
  std::vector<bool> keep(SEQLEN, false);
  int recent_count = std::max(1, (int)(h2o_recent_budget * seq));
  int heavy_count = std::max(1, (int)(h2o_heavy_budget * seq));
  for (int i = std::max(0, seq - recent_count); i < seq; i++) keep[i] = true;
  keep[0] = true; // attention sink，防止 softmax 全 -inf -> NaN
  std::vector<int> cand;
  for (int i = 1; i < seq; i++) {
    if (!keep[i]) cand.push_back(i);
  }
  std::sort(cand.begin(), cand.end(), [&](int a, int b) {
    return h2o_importance[a] > h2o_importance[b];
  });
  int take = std::max(0, heavy_count - 1); // 位置0 已占 1 个 heavy 名额
  for (int i = 0; i < (int)cand.size() && i < take; i++) keep[cand[i]] = true;
  h2o_keep = keep;
  h2o_keep_count = 0;
  for (int i = 0; i < seq; i++) {
    if (keep[i]) h2o_keep_count++;
  }
  if (h2o_debug) {
    printf("[h2o] seq=%d keep=%d (recent=%d heavy=%d) top8_imp:", seq,
           h2o_keep_count, recent_count, heavy_count);
    for (int i = 0; i < seq && i < 8; i++) printf(" %.0f", h2o_importance[i]);
    printf(" ... top_keep:");
    std::vector<int> idx(seq);
    for (int i = 0; i < seq; i++) idx[i] = i;
    std::sort(idx.begin(), idx.end(), [&](int a, int b) {
      return h2o_importance[a] > h2o_importance[b];
    });
    for (int k = 0; k < 12 && k < (int)idx.size(); k++) {
      printf(" %d(%.0f)%s", idx[k], h2o_importance[idx[k]],
             keep[idx[k]] ? "*" : "");
    }
    printf("\n");
  }
}

// [H2O] 两遍 prefill：
//   Pass A: 全因果 mask 跑一遍，拿 K/V 打分选保留集
//   Pass B: 用 H2O mask 重跑（KV 与 Pass A 相同，覆盖写入 decode 缓存），出最终 logits
void Qwen::run_prefill_to_lm_h2o(std::vector<int> &tokens) {
  run_prefill(tokens, false);
  h2o_score_from_cache();
  h2o_select(token_length);
  run_prefill(tokens, true);
  run_lm_for_last_token();
}

int Qwen::forward_first(std::vector<int> &tokens) {
  if (h2o) {
    run_prefill_to_lm_h2o(tokens);
  } else {
    run_prefill_to_lm(tokens);
  }

  auto &lm_out_mem = net_lm->stages[0].output_mems[0];
  int token = 0;
  if (generation_mode == "greedy") {
    token = greedy_search(net_greedy_head, lm_out_mem);
  } else if (generation_mode == "penalty_sample") {
    token = penalty_sample(net_penalty_sample_head, lm_out_mem);
  }

  visited_tokens[token_length] = token;
  token_length += 1;
  return token;
}

// [PPL 补丁] 返回最后一个 token 的完整 logits（vocab_size 维 float）
std::vector<float> Qwen::forward_first_logits(std::vector<int> &tokens) {
  if (h2o) {
    run_prefill_to_lm_h2o(tokens);
  } else {
    run_prefill_to_lm(tokens);
  }

  // net_launch 是异步入队，必须同步等待 lm_head 计算完成，
  // 否则下面的 bm_memcpy_d2s 会拷到半成品数据（竞态）
  bm_thread_sync(bm_handle);

  auto &lm_out_mem = net_lm->stages[0].output_mems[0];

  // 计算 logits 总长度（vocab_size）
  int vocab_size = 1;
  auto &out_shape = net_lm->stages[0].output_shapes[0];
  for (int i = 0; i < out_shape.num_dims; i++) {
    vocab_size *= out_shape.dims[i];
  }

  std::vector<float> logits(vocab_size);
  int dtype = net_lm->output_dtypes[0];
  size_t mem_size = bm_mem_get_device_size(lm_out_mem);
  std::cout << "[debug] lm_head dtype=" << dtype
            << " (BM_FLOAT32=" << BM_FLOAT32
            << ", BM_FLOAT16=" << BM_FLOAT16
            << ", BM_BFLOAT16=" << BM_BFLOAT16 << ")"
            << ", mem_size=" << mem_size
            << ", vocab_size=" << vocab_size << std::endl;

  if (dtype == BM_BFLOAT16) {
    std::vector<uint16_t> bf16(vocab_size);
    bm_memcpy_d2s(bm_handle, bf16.data(), lm_out_mem);
    for (int i = 0; i < vocab_size; i++) {
      uint32_t bits = ((uint32_t)bf16[i]) << 16; // bf16 -> fp32 高 16 位
      float f;
      memcpy(&f, &bits, sizeof(f));
      logits[i] = f;
    }
  } else if (dtype == BM_FLOAT16) {
    // fp16 -> fp32：逐位转换（1 符号 + 5 指数 + 10 尾数）
    std::vector<uint16_t> fp16(vocab_size);
    bm_memcpy_d2s(bm_handle, fp16.data(), lm_out_mem);
    for (int i = 0; i < vocab_size; i++) {
      uint16_t h = fp16[i];
      uint32_t sign = ((uint32_t)(h & 0x8000)) << 16;
      uint32_t exp = (h >> 10) & 0x1F;
      uint32_t mant = h & 0x3FF;
      uint32_t bits;
      if (exp == 0) {
        if (mant == 0) {
          bits = sign; // ±0
        } else {
          // 非规格化数
          exp = 127 - 15 + 1;
          while ((mant & 0x400) == 0) {
            mant <<= 1;
            exp--;
          }
          mant &= 0x3FF;
          bits = sign | (exp << 23) | (mant << 13);
        }
      } else if (exp == 0x1F) {
        bits = sign | 0x7F800000 | (mant << 13); // Inf/NaN
      } else {
        bits = sign | ((exp - 15 + 127) << 23) | (mant << 13);
      }
      float f;
      memcpy(&f, &bits, sizeof(f));
      logits[i] = f;
    }
  } else {
    // float32（或其他按 4 字节浮点处理）
    bm_memcpy_d2s(bm_handle, logits.data(), lm_out_mem);
  }
  return logits;
}

int Qwen::forward_next() {
  int cur_token = visited_tokens[token_length - 1];

  std::vector<uint16_t> attention_mask(SEQLEN + 1, 0);
  for (int i = token_length - 1; i < SEQLEN; i++) {
    attention_mask[i] = mask_value;
  }
  // [H2O] decode 时驱逐：被驱逐的历史位置不可见（当前步位置保持可见）
  if (h2o) {
    for (int i = 0; i < token_length - 1; i++) {
      if (!h2o_keep[i]) attention_mask[i] = mask_value;
    }
  }

  auto in_mem = net_embed_cache->stages[0].input_mems[0];
  auto out_mem = net_embed_cache->stages[0].output_mems[0];
  bm_memcpy_s2d(bm_handle, in_mem, (void *)&cur_token);
  net_launch(net_embed_cache);

  auto &blk_in0 = net_decode_block->stages[0].input_mems[0];
  auto &blk_in1 = net_decode_block->stages[0].input_mems[1];
  auto &blk_in2 = net_decode_block->stages[0].input_mems[2];
  empty(bm_handle, blk_in0);
  d2d(blk_in0, out_mem, 0, 0, hidden_bytes);
  int32_t position_id = token_length - 1;
  bm_memcpy_s2d(bm_handle, blk_in1, (void *)&position_id);
  bm_memcpy_s2d(bm_handle, blk_in2, (void *)attention_mask.data());
  // [k8pc] scale 输入在 prefill 时已写入 decode 输入内存，decode 每步保持不变
  net_launch(net_decode_block);

  for (int i = 0; i < num_layers; i++) {
    auto &dec_hist_k = net_decode_block->stages[0].input_mems[3 + i];
    auto &dec_hist_v =
        net_decode_block->stages[0].input_mems[3 + num_layers + i];
    auto &dec_past_k = net_decode_block->stages[0].output_mems[1 + i];
    auto &dec_past_v =
        net_decode_block->stages[0].output_mems[1 + num_layers + i];
    // k4pc/BF16: decode 输出 (SEQLEN+1) slots，新 token 在 offset SEQLEN*kv_bytes
    // k8pc/INT8: decode 输出只有 1 个新 token slot（shape [1,1,2,128]），在 offset 0
    unsigned int src_off = k8pc ? 0 : SEQLEN * kv_bytes;
    bm_memcpy_d2d_byte(bm_handle, dec_hist_k, (token_length - 1) * kv_bytes,
                       dec_past_k, src_off, kv_bytes);
    bm_memcpy_d2d_byte(bm_handle, dec_hist_v, (token_length - 1) * kv_bytes,
                       dec_past_v, src_off, kv_bytes);
  }

  auto &lm_in_mem = net_lm->stages[0].input_mems[0];
  auto &lm_out_mem = net_lm->stages[0].output_mems[0];
  auto &dec_hidden = net_decode_block->stages[0].output_mems[0];
  d2d(lm_in_mem, dec_hidden, 0, 0, hidden_bytes);
  net_launch(net_lm);

  int token = 0;
  if (generation_mode == "greedy") {
    token = greedy_search(net_greedy_head, lm_out_mem);
  } else if (generation_mode == "penalty_sample") {
    token = penalty_sample(net_penalty_sample_head, lm_out_mem);
  }

  visited_tokens[token_length] = token;
  token_length += 1;
  return token;
}

// [k8pc 生成] decode 一步 + lm_head，返回完整 logits（不推进 token_length，由 push_token 负责）
std::vector<float> Qwen::forward_next_logits() {
  int cur_token = visited_tokens[token_length - 1];

  std::vector<uint16_t> attention_mask(SEQLEN + 1, 0);
  for (int i = token_length - 1; i < SEQLEN; i++) {
    attention_mask[i] = mask_value;
  }
  // [H2O] decode 时驱逐：被驱逐的历史位置不可见（当前步位置保持可见）
  if (h2o) {
    for (int i = 0; i < token_length - 1; i++) {
      if (!h2o_keep[i]) attention_mask[i] = mask_value;
    }
  }

  auto in_mem = net_embed_cache->stages[0].input_mems[0];
  auto out_mem = net_embed_cache->stages[0].output_mems[0];
  bm_memcpy_s2d(bm_handle, in_mem, (void *)&cur_token);
  net_launch(net_embed_cache);

  auto &blk_in0 = net_decode_block->stages[0].input_mems[0];
  auto &blk_in1 = net_decode_block->stages[0].input_mems[1];
  auto &blk_in2 = net_decode_block->stages[0].input_mems[2];
  empty(bm_handle, blk_in0);
  d2d(blk_in0, out_mem, 0, 0, hidden_bytes);
  int32_t position_id = token_length - 1;
  bm_memcpy_s2d(bm_handle, blk_in1, (void *)&position_id);
  bm_memcpy_s2d(bm_handle, blk_in2, (void *)attention_mask.data());
  // [k8pc] scale 输入在 prefill 时已写入 decode 输入内存，decode 每步保持不变
  net_launch(net_decode_block);

  for (int i = 0; i < num_layers; i++) {
    auto &dec_hist_k = net_decode_block->stages[0].input_mems[3 + i];
    auto &dec_hist_v =
        net_decode_block->stages[0].input_mems[3 + num_layers + i];
    auto &dec_past_k = net_decode_block->stages[0].output_mems[1 + i];
    auto &dec_past_v =
        net_decode_block->stages[0].output_mems[1 + num_layers + i];
    // k4pc/BF16: decode 输出 (SEQLEN+1) slots，新 token 在 offset SEQLEN*kv_bytes
    // k8pc/INT8: decode 输出只有 1 个新 token slot（shape [1,1,2,128]），在 offset 0
    unsigned int src_off = k8pc ? 0 : SEQLEN * kv_bytes;
    bm_memcpy_d2d_byte(bm_handle, dec_hist_k, (token_length - 1) * kv_bytes,
                       dec_past_k, src_off, kv_bytes);
    bm_memcpy_d2d_byte(bm_handle, dec_hist_v, (token_length - 1) * kv_bytes,
                       dec_past_v, src_off, kv_bytes);
  }

  auto &lm_in_mem = net_lm->stages[0].input_mems[0];
  auto &lm_out_mem = net_lm->stages[0].output_mems[0];
  auto &dec_hidden = net_decode_block->stages[0].output_mems[0];
  d2d(lm_in_mem, dec_hidden, 0, 0, hidden_bytes);
  net_launch(net_lm);

  // net_launch 异步入队，必须同步等待 lm_head 完成
  bm_thread_sync(bm_handle);

  // 计算 vocab_size 并拷贝完整 logits
  int vocab_size = 1;
  auto &out_shape = net_lm->stages[0].output_shapes[0];
  for (int i = 0; i < out_shape.num_dims; i++) {
    vocab_size *= out_shape.dims[i];
  }
  std::vector<float> logits(vocab_size);
  int dtype = net_lm->output_dtypes[0];
  if (dtype == BM_BFLOAT16) {
    std::vector<uint16_t> bf16(vocab_size);
    bm_memcpy_d2s(bm_handle, bf16.data(), lm_out_mem);
    for (int i = 0; i < vocab_size; i++) {
      uint32_t bits = ((uint32_t)bf16[i]) << 16;
      float f;
      memcpy(&f, &bits, sizeof(f));
      logits[i] = f;
    }
  } else if (dtype == BM_FLOAT16) {
    std::vector<uint16_t> fp16(vocab_size);
    bm_memcpy_d2s(bm_handle, fp16.data(), lm_out_mem);
    for (int i = 0; i < vocab_size; i++) {
      uint16_t h = fp16[i];
      uint32_t sign = ((uint32_t)(h & 0x8000)) << 16;
      uint32_t exp = (h >> 10) & 0x1F;
      uint32_t mant = h & 0x3FF;
      uint32_t bits;
      if (exp == 0) {
        if (mant == 0) {
          bits = sign;
        } else {
          exp = 127 - 15 + 1;
          while ((mant & 0x400) == 0) {
            mant <<= 1;
            exp--;
          }
          mant &= 0x3FF;
          bits = sign | (exp << 23) | (mant << 13);
        }
      } else if (exp == 0x1F) {
        bits = sign | 0x7F800000 | (mant << 13);
      } else {
        bits = sign | ((exp - 15 + 127) << 23) | (mant << 13);
      }
      float f;
      memcpy(&f, &bits, sizeof(f));
      logits[i] = f;
    }
  } else {
    bm_memcpy_d2s(bm_handle, logits.data(), lm_out_mem);
  }
  return logits;
}

// [k8pc 生成] 记录生成 token，推进 token_length
void Qwen::push_token(int token) {
  visited_tokens[token_length] = token;
  token_length += 1;
}

PYBIND11_MODULE(chat, m) {
  pybind11::class_<Qwen>(m, "Qwen")
      .def(pybind11::init<>())
      .def("init", &Qwen::init)
      .def("forward_first", &Qwen::forward_first)
      .def("forward_next", &Qwen::forward_next)
      .def("forward_next_logits", &Qwen::forward_next_logits)
      .def("push_token", &Qwen::push_token)
      .def("forward_first_logits", &Qwen::forward_first_logits)
      .def("deinit", &Qwen::deinit)
      .def_readwrite("SEQLEN", &Qwen::SEQLEN)
      .def_readwrite("token_length", &Qwen::token_length)
      .def_readwrite("num_layers", &Qwen::num_layers)
      .def_readwrite("temperature", &Qwen::temperature)
      .def_readwrite("top_p", &Qwen::top_p)
      .def_readwrite("repeat_penalty", &Qwen::repeat_penalty)
      .def_readwrite("repeat_last_n", &Qwen::repeat_last_n)
      .def_readwrite("generation_mode", &Qwen::generation_mode)
      .def_readwrite("lmhead_with_topk", &Qwen::lmhead_with_topk)
      .def_readwrite("h2o", &Qwen::h2o)
      .def_readwrite("h2o_heavy_budget", &Qwen::h2o_heavy_budget)
      .def_readwrite("h2o_recent_budget", &Qwen::h2o_recent_budget)
      .def_readwrite("h2o_debug", &Qwen::h2o_debug)
      .def_readonly("h2o_keep_count", &Qwen::h2o_keep_count);
}

