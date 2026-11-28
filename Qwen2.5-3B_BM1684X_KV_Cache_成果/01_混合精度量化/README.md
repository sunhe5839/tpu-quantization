# 混合精度量化（F16 + W4BF16 分层量化）

本目录整理 Qwen2.5-3B 在 BM1684X 上的**混合精度量化**工作：用层敏感度分析挑出对量化敏感的子层用 **F16** 保护，其余层仍用 **W4BF16**，在精度与体积/速度之间取折中。

## 1. 方法

### 1.1 敏感层筛选

对每一层（36 层 × 每层若干子模块）分别测量"该层量化前后的输出差异"，用两个指标：

| 指标 | 含义 |
|---|---|
| **余弦相似度（cos）** | 量化前后输出的方向一致性，越接近 1 越不敏感 |
| **KL 散度（KL）** | 量化前后输出分布的差异，越小越不敏感 |

两个指标各自给出一份敏感层清单，再取：

- **交集（consensus）**：两个指标都判定为敏感的层 → 最可靠，**365 层**；
- **并集（union）**：任一指标判定敏感即纳入 → 覆盖更全，**530 层**。

本项目主用 **交集 365 层**（精度/体积折中更好）。

产物：

- `code/qtable_cos_kl_consensus.txt`（365 层）
- `code/qtable_cos_kl_union.txt`（530 层）

qtable 格式为两列：`op_name quantize_mode`，例如：

```
model.layers.0.mlp.down_proj F16
model.layers.0.self_attn.q_proj F16
```

### 1.2 编译策略

| 模块 | 精度 | 说明 |
|---|---|---|
| embedding | BF16 | 输入是 int32 token id，保持 BF16 |
| block（prefill / decode） | **F16 + W4BF16 混合** | qtable 中的层用 F16，其余 W4BF16 |
| lm_head | BF16 | 输出 logits，保持较高精度 |

qtable 通过 `llm_convert` 的 `--quantize_table` 传入，工具链按 op 名逐层覆盖量化模式。

## 2. 结果（2457 位置，同一口径）

| 指标 | 数值 |
|---|---|
| PPL | **10.3012** |
| 平均 NLL | 2.3323 |
| 评估位置 | 2457 |
| 单次前向延迟 | 0.552 s |
| bmodel 体积 | 3.86 GB |

对比参考：

| 方案 | PPL | 体积 | 延迟 |
|---|---|---|---|
| 纯 W4BF16 | —（见 KV 目录 k8pc 的权重部分） | 2.15 GB | 0.054 s/token |
| **混合精度（F16+W4，365 层）** | **10.301** | 3.86 GB | 0.552 s/prefill |
| 纯 INT8（W8BF16） | 未测 | 3.30 GB | — |

结论：混合精度用 **+1.7 GB 体积**换来了接近旋转量化的精度（10.30 vs QuaRot 10.16），适合"体积不敏感、精度优先"的部署场景。

> 注意：混合精度与旋转量化是**正交**的，理论上可以叠加（敏感层 F16 + 其余层旋转后 W4），本项目未做叠加实验。

## 3. 复现流程

```bash
# 1) 导出 ONNX（embedding / lm_head / block / cache）
bash code/step1_export_onnx.sh

# 2) 编译 F16+INT4 混合 bmodel
bash code/step2_compile_f16_int4.sh

# 3) 若修改了 position_ids 相关导出，仅重编 decode_block 并重新合并
bash code/step2b_recompile_decode.sh

# 4) 评测
python3 ../03_KV_Cache量化/code/eval_ppl.py \
  -m /workspace/qwen_mixed_precision/qwen2.5-3b-mixed-f16-int4-seq512-1dev.bmodel \
  -c <config> --test_data <wikitext> --output ppl_mixed.json
```

## 4. 文件说明

| 文件 | 作用 |
|---|---|
| `code/step1_export_onnx.sh` | 导出 ONNX（seq 512，embedding/lm_head/block/cache） |
| `code/step2_compile_f16_int4.sh` | 编译各子模块并按 qtable 合并为混合精度 bmodel |
| `code/step2b_recompile_decode.sh` | 只重编 decode_block（修复 RoPE position_ids 后使用） |
| `code/qtable_cos_kl_consensus.txt` | 交集敏感层表（365 层，主用） |
| `code/qtable_cos_kl_union.txt` | 并集敏感层表（530 层） |
| `results/ppl_mixed.json` | 全量评测结果 |
| `results/ppl_mixed_detail.txt` | 逐位置 NLL 明细 |
| `docs/参考_INT8_vs_INT4性能对比.md` | 纯 INT8 / 纯 INT4 bmodel 的速度与显存对比（选型参考） |

## 5. 踩坑

1. **decode 的 RoPE position 必须显式输入**：`BlockCache` 早期版本固定用 position 0 的 cos/sin，导致 decode 输出乱码；需在 cache.onnx 中增加 `position_ids` 输入并重编 decode_block（即 `step2b` 的由来）。
2. **qtable 的 op 名必须与 ONNX 完全一致**，否则该层不会被覆盖（静默按默认量化处理）。
3. **敏感层越多体积越大**：365 层 → 3.86 GB，若改用并集 530 层体积会进一步上升。
