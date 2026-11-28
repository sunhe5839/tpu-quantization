#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
bmodel PPL 评估脚本（全词表 softmax，真 PPL）

依赖补丁版 chat.so（chat_ppl_patch.cpp 编译），需要 forward_first_logits 接口。

方法：滑窗式
  - 窗口大小 = SEQLEN（512），步长 = stride（默认 256）
  - 每个窗口：把窗口内所有 token 一次性送入 prefill，
    取最后一个位置的 logits 只能预测窗口内最后一个 token 的下一个 token。
    因此采用"逐位置"方式：对窗口内每个位置 i，用 tokens[:i+1] 做一次
    forward_first_logits，取 logits 对 tokens[i+1] 计算 NLL。
  - 为控制耗时，默认只对每个窗口的最后 --eval_positions 个位置求 NLL。

用法：
  python3 eval_ppl.py \
      -m /workspace/qwen_gsr/qwen2.5-3b-gsr-w4f16-seq512-1dev.bmodel \
      -c /workspace/qwen_gsr/config \
      --test_data wikitext-2_test.txt \
      [--stride 256] [--max_tokens 10000] [--output ppl_gsr.json]
"""

import argparse
import json
import math
import time

import numpy as np
import chat
from transformers import AutoTokenizer


def log_softmax(logits):
    """数值稳定的 log_softmax（numpy）"""
    x = np.asarray(logits, dtype=np.float64)
    x = x - x.max()
    log_sum_exp = math.log(np.exp(x).sum())
    return x - log_sum_exp


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-m", "--model_path", required=True)
    parser.add_argument("-c", "--config_path", required=True)
    parser.add_argument("-d", "--devid", type=int, default=0)
    parser.add_argument("--test_data", required=True, help="wikitext-2 test.txt")
    parser.add_argument("--stride", type=int, default=256)
    parser.add_argument("--max_tokens", type=int, default=10000,
                        help="最多评估的 token 数（控制耗时）")
    parser.add_argument("--eval_positions", type=int, default=64,
                        help="每个窗口评估最后多少个位置的 NLL")
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    # 加载数据
    with open(args.test_data, "r", encoding="utf-8") as f:
        text = f.read()

    tokenizer = AutoTokenizer.from_pretrained(args.config_path,
                                              trust_remote_code=True)
    encodings = tokenizer(text, return_tensors="np")
    input_ids = encodings.input_ids[0]
    total_tokens = min(len(input_ids), args.max_tokens)
    print(f"总 token 数: {len(input_ids)}, 评估前 {total_tokens} 个")

    # 加载模型
    model = chat.Qwen()
    model.generation_mode = "greedy"
    model.init([args.devid], args.model_path)
    SEQLEN = model.SEQLEN
    print(f"SEQLEN={SEQLEN}")

    if not hasattr(model, "forward_first_logits"):
        raise RuntimeError("chat.so 缺少 forward_first_logits 接口，"
                           "请用 chat_ppl_patch.cpp 重编")

    # 滑窗评估
    nlls = []
    latencies = []
    evaluated = 0

    for begin in range(0, total_tokens - 1, args.stride):
        end = min(begin + SEQLEN, total_tokens)
        window = input_ids[begin:end].tolist()
        win_len = len(window)
        if win_len < 2:
            break

        # 评估窗口内最后 eval_positions 个位置（每个位置预测下一个 token）
        start_pos = max(1, win_len - args.eval_positions)
        for pos in range(start_pos, win_len - 1):
            prefix = window[:pos + 1]
            target = window[pos + 1]

            t0 = time.time()
            logits = model.forward_first_logits(prefix)
            latencies.append(time.time() - t0)

            log_probs = log_softmax(logits)
            nll = -log_probs[target]
            nlls.append(nll)
            evaluated += 1

        if end >= total_tokens:
            break
        print(f"  窗口 [{begin}:{end}] 完成, 累计评估 {evaluated} 个位置",
              flush=True)

    # 汇总
    ppl = math.exp(sum(nlls) / len(nlls))
    avg_latency = sum(latencies) / len(latencies)

    print("\n" + "=" * 60)
    print("PPL 评估结果")
    print("=" * 60)
    print(f"bmodel           : {args.model_path}")
    print(f"评估位置数       : {evaluated}")
    print(f"PPL              : {ppl:.4f}")
    print(f"平均 NLL         : {sum(nlls)/len(nlls):.4f}")
    print(f"单次前向延迟     : {avg_latency:.4f} s")
    print("=" * 60)

    if args.output:
        result = {
            "model": args.model_path,
            "ppl": ppl,
            "avg_nll": sum(nlls) / len(nlls),
            "evaluated_positions": evaluated,
            "avg_forward_latency_s": avg_latency,
            "stride": args.stride,
            "eval_positions": args.eval_positions,
        }
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2)
        print(f"结果已保存: {args.output}")


if __name__ == "__main__":
    main()
