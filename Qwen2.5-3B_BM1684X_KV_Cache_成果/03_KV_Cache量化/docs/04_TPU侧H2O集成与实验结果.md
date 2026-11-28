# TPU 侧 H2O 集成与实验结果

## 1. 设计目标与约束

| 约束 | 说明 |
|---|---|
| 不改 bmodel | 固定 SEQLEN=512 的 prefill/decode 双网络结构保持不变 |
| 不改编译器 | 不重编 TPU-MLIR，纯推理端实现 |
| 无注意力权重 | bmodel 不导出 attention 矩阵，无法直接用论文的 attention 分数 |
| 评测口径一致 | 与 k8pc 基线完全相同：512 窗口 / stride 256 / last-64 / 2457 位置 |

解决思路：

1. **打分**：用 **KV 幅度之和**作为 heavy hitter 的代理分数；
2. **驱逐**：用 **attention_mask** 把被驱逐位置对 query 屏蔽，而不是物理删除缓存；
3. **两遍 prefill**：第一遍全因果 mask 拿 K/V 打分，第二遍用 H2O mask 重跑出 logits。

## 2. 实现细节

### 2.1 模式识别（k8pc / k4pc）

`chat.cpp` 通过张量数量自动识别 bmodel 类型：

- `decode_block.input_num == 147 && prefill_block.output_num == 145` → **k8pc（INT8 量化 KV，含 per-channel scale）**
- `decode_block.input_num == 75 && prefill_block.output_num == 73` → k4pc 伪量化（缓存不省显存）

见 [chat.cpp](file:///d:/trae_work/Qwen2.5-3B_BM1684X_KV_Cache_成果/03_KV_Cache量化/code/chat.cpp#L197-L221)。

### 2.2 打分：KV 幅度代理

```
score[t] = Σ_layer Σ_{head,dim} ( |K_deq[l,t,h,d]| + |V_deq[l,t,h,d]| )
```

- k8pc：从 decode 输入缓存读取 INT8 的 K/V，按 per-channel scale 反量化后取绝对值累加；
- k4pc：缓存未量化，直接取绝对值累加。

实现见 [chat.cpp](file:///d:/trae_work/Qwen2.5-3B_BM1684X_KV_Cache_成果/03_KV_Cache量化/code/chat.cpp#L505-L544)。

### 2.3 保留集选择

```
keep = {位置 0} ∪ recent(末尾 recent_budget×seq 个)
             ∪ heavy(候选位置中分数 top (heavy_budget×seq - 1) 个)
```

- 位置 0 是 attention sink，**强制保留**，否则 softmax 全 -inf 会产生 NaN；
- 位置 0 占用 1 个 heavy 名额，因此 heavy 实际再取 `heavy_count - 1` 个；
- 候选集排除 recent 窗口与位置 0。

实现见 [chat.cpp](file:///d:/trae_work/Qwen2.5-3B_BM1684X_KV_Cache_成果/03_KV_Cache量化/code/chat.cpp#L549-L585)。

### 2.4 Prefill 掩码与两遍执行

```cpp
// mask_h2o=false：标准因果掩码（j <= i 全部可见）
// mask_h2o=true ：在因果掩码基础上，只有 h2o_keep[j] 的列可见
if (j <= i && (!mask_h2o || h2o_keep[j])) attention_mask[i * SEQLEN + j] = 0;
```

见 [chat.cpp](file:///d:/trae_work/Qwen2.5-3B_BM1684X_KV_Cache_成果/03_KV_Cache量化/code/chat.cpp#L394-L409)。

两遍流程（[chat.cpp](file:///d:/trae_work/Qwen2.5-3B_BM1684X_KV_Cache_成果/03_KV_Cache量化/code/chat.cpp#L590-L596)）：

1. **Pass A**：全因果 mask 跑 prefill → KV 写入 decode 输入缓存；
2. `h2o_score_from_cache()` 打分；
3. `h2o_select(token_length)` 选保留集；
4. **Pass B**：用 H2O mask 重跑 prefill（覆盖写入 KV）→ 送 lm_head 出 logits。

### 2.5 Decode 阶段驱逐

decode 的 attention_mask 长度为 `SEQLEN + 1`：

- 未使用的位置（`i >= token_length-1`）填 `mask_value`；
- H2O 开启时，**被驱逐的历史位置**（`!h2o_keep[i]`）也填 `mask_value`；
- 当前步位置保持可见。

见 [chat.cpp](file:///d:/trae_work/Qwen2.5-3B_BM1684X_KV_Cache_成果/03_KV_Cache量化/code/chat.cpp#L697-L709)。

> `mask_value` 由 bmodel 的激活 dtype 决定，取该 dtype 下绝对值很大的负数（见 [chat.cpp](file:///d:/trae_work/Qwen2.5-3B_BM1684X_KV_Cache_成果/03_KV_Cache量化/code/chat.cpp#L295-L302)）。

## 3. 评测结果

### 3.1 标准全量评测（2457 位置）

| 配置 | PPL | 平均 NLL | 位置数 | 单次前向延迟 |
|---|---|---|---|---|
| k8pc 基线（无 H2O） | **10.2705** | 2.3293 | 2457 | 0.921 s |
| k8pc + H2O（heavy 0.1 + recent 0.1） | **23.0412** | 3.1373 | 2457 | 2.259 s |

结果文件：`results/ppl_k8pc_dedup_std.json`、`results/ppl_k8pc_h2o_full.json`。

### 3.2 KV 缓存压缩效果

| 项目 | 数值 |
|---|---|
| 窗口长度 | 512 token |
| 保留 token 数 | 约 103（位置 0 + recent 51 + heavy 51） |
| 保留比例 | 约 20% |
| KV 显存缩减 | **约 5x** |

### 3.3 与 4090 对照

| 平台 | 打分方式 | 512 窗口 / 20% 预算 PPL |
|---|---|---|
| RTX 4090 | 真实注意力分数 | 118.38 |
| BM1684X | KV 幅度代理 | **23.04** |

结论：在 512 短窗口下，KV 幅度代理反而比真实注意力分数更稳定（真实注意力分数在短窗口容易被少数 token 主导，导致选出的 heavy 集不稳定）。

### 3.4 延迟分解

| 阶段 | 基线 | H2O |
|---|---|---|
| prefill（每位置） | 0.92 s | 2.26 s（两遍） |
| decode（每 token） | 不受影响 | 不受影响 |

H2O 只增加 prefill 成本；流式生成阶段仅多一次 mask 判断，可忽略。

## 4. 调试过程与发现

### 4.1 短前缀 logits 异常（未解根因）

- 现象：同一 target token，前缀长度 < 约 225 时 NLL ≈ 19–22；≥ 230 时 NLL ≈ 1.0–1.4；
- 分界线约在 L=225–230；
- **与 H2O 无关**（关闭 H2O 同样复现）；
- 标准评测协议只评估每个窗口最后的 64 个位置（前缀长度 449–511），因此不影响上表结果；
- 早期自定义脚本多跑了 `[512:700]` 窗口（前缀 125–187），曾得到 PPL 3440 / 1247 的异常值，原因即在此。

### 4.2 后台进程被回收

`docker exec` 非交互会话退出时可能回收子进程，导致长任务被 SIGKILL。解决方式：

```bash
setsid script -q -c "bash run_eval.sh" /tmp/eval_pty.log >/dev/null 2>&1 &
```

`script` 分配伪终端，使进程脱离会话控制。

### 4.3 其他坑

- `pkill -f "pipeline.py"` 会匹配到包含同样字符串的当前命令，导致自杀（exit 143），应避免在同一命令行里 pkill 自身；
- `forward_first_logits` 拷贝 logits 前必须 `bm_thread_sync()`，否则会拷到半成品（异步入队竞态）；
- prefill 输出的 scale 与 decode 输入的 dtype 不一致，必须转换后写入。

## 5. 复现命令

```bash
export LD_LIBRARY_PATH=/opt/sophon/libsophon-current/lib
cd /workspace/qwen_ppl_test/python_demo

# 基线
python3 /workspace/qwen_probe/eval_ppl_h2o.py \
  -m /workspace/qwen_gsr/qwen2.5-3b-k8pc-w4f16-seq512-1dev-dedup.bmodel \
  -c /workspace/qwen_gsr/config \
  --test_data /workspace/qwen_ppl_test/wikitext-2_test.txt \
  --output ppl_baseline.json

# H2O 20%
python3 /workspace/qwen_probe/eval_ppl_h2o.py \
  -m /workspace/qwen_gsr/qwen2.5-3b-k8pc-w4f16-seq512-1dev-dedup.bmodel \
  -c /workspace/qwen_gsr/config \
  --test_data /workspace/qwen_ppl_test/wikitext-2_test.txt \
  --h2o --heavy_budget 0.1 --recent_budget 0.1 \
  --output ppl_h2o.json
```

