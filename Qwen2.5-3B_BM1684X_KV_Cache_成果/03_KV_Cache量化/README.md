# KV Cache 量化与压缩

本目录整理 Qwen2.5-3B 在 BM1684X 上的 **KV Cache 优化**工作，包含两条互补路线：

1. **K8V8（k8pc）—— INT8 量化 KV**：KV Cache 以 INT8 per-channel 形式存放，读取时由 GDMA 在搬运过程中动态反量化为 F16，显存减半，PPL 接近无损；
2. **H2O —— Token 级驱逐**：在 KV 缓存基础上按重要度只保留约 20% 的 token，实现约 5x 额外压缩；纯运行时实现，不改 bmodel / 编译器。

> 混淆说明：H2O 是 token 级"压缩"而非"量化"，但它与 K8V8 同属 KV Cache 显存优化，且两者在实验中叠加验证过，因此放在同一目录。

## 1. 核心结果（2457 位置，同一口径）

| 配置 | PPL | KV 显存 | 单次前向延迟 |
|---|---|---|---|
| 未量化 KV（参考） | 10.83 | 1x | — |
| **K8V8 基线（k8pc）** | **10.27** | **2x 缩减** | 0.921 s |
| **K8V8 + H2O（20% 预算）** | **23.04** | **约 10x 缩减**（2x × 5x） | 2.259 s |
| k4pc（K INT4 伪量化，对照） | 21.45 | 1x（伪量化不省显存） | 1.091 s |

- K8V8 的量化误差只发生在存储环节（INT8 存放 + GDMA 动态反量化回 F16），PPL 10.27 接近 W4 旋转方案的 SOTA（QuaRot 10.16）；
- H2O 20% 预算下，每 512 token 窗口只保留约 103 个（位置 0 + recent 51 + heavy 51）；
- H2O 需双遍 prefill（打分 + 重跑），prefill 延迟约 2.5x；decode 逐 token 不受影响。

## 2. 文档索引

| 文档 | 内容 |
|---|---|
| [01_H2O_论文解读_简版.md](docs/01_H2O_论文解读_简版.md) | 组会可直接粘贴的 H2O 简版介绍 |
| [02_H2O_论文解读_详细版.md](docs/02_H2O_论文解读_详细版.md) | 可照着念的详细讲稿（含公式与工程改造） |
| [03_K8V8_INT8_KV实现说明.md](docs/03_K8V8_INT8_KV实现说明.md) | K8V8 原理、量化粒度、三层改动、踩坑 |
| [04_TPU侧H2O集成与实验结果.md](docs/04_TPU侧H2O集成与实验结果.md) | H2O 在 chat.cpp 的实现、全量评测、调试发现 |
| [06_代码文件说明.md](docs/06_代码文件说明.md) | 每个源码文件的作用与关键接口 |

## 3. 代码索引

| 文件 | 作用 |
|---|---|
| `code/chat.cpp` | 推理核心：k8pc 模式识别、scale 搬运、H2O 打分/选择/双遍 prefill、decode 掩码 |
| `code/CMakeLists.txt` | `chat.so` 编译配置（pybind11 + bmrt） |
| `code/export_onnx_layer.py` | KV 量化 ONNX 导出（`--kv_quant_mode k8_pc / k4_pc`，含在线 Q/K FWHT 旋转） |
| `code/eval_ppl.py` | 标准 PPL 评测（512 窗口 / stride 256 / last-64 / 2457 位置） |
| `code/eval_ppl_h2o.py` | 带 H2O 参数的 PPL 评测 |
| `code/gen_k8pc.py` / `code/gen_k8_probe.sh` | k8pc 生成验证（host argmax，绕过 greedy_head） |
| `code/bench_gen.py` | 生成速度评测（FTL / 每 token 时延 / TPS） |
| `code/diag_h2o.py` | 逐前缀长度诊断（定位崩溃点、检查 keep_count） |
| `code/time_h2o.py` | H2O 开/关耗时对比 |
| `code/ctrl_h2o.py` | 三组对照实验（OFF / 100% / 20% 预算） |
| `code/pipeline.py` | 官方交互式对话 demo |

## 4. 结果文件

| 文件 | 内容 |
|---|---|
| `results/ppl_k8pc_dedup_std.json` | **K8V8 基线**：PPL 10.2705，2457 位置 |
| `results/ppl_k8pc_h2o_full.json` | **K8V8 + H2O 20%**：PPL 23.0412，2457 位置 |
| `results/ppl_k4pc.json` | K INT4 伪量化对照：PPL 21.449 |
| `results/ppl_recheck_baseline.json` | 基线复测（441 位置子集）：8.8809，验证设备稳定 |
| `results/ppl_k8pc_h2oso_baseline_quick.json` | 基线快速验证（441 位置）：8.8809 |
| `results/ppl_baseline700.json` | 700 token 短评测：6.5085（仅 126 位置，口径不同，勿横向比较） |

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

# H2O 20% 预算
python3 /workspace/qwen_probe/eval_ppl_h2o.py \
  -m /workspace/qwen_gsr/qwen2.5-3b-k8pc-w4f16-seq512-1dev-dedup.bmodel \
  -c /workspace/qwen_gsr/config \
  --test_data /workspace/qwen_ppl_test/wikitext-2_test.txt \
  --h2o --heavy_budget 0.1 --recent_budget 0.1 \
  --output ppl_h2o.json
```

编译 `chat.so`：

```bash
cd /workspace/qwen_ppl_test/python_demo
mkdir -p build && cd build && cmake .. && make -j
```

## 6. 关键结论与边界

1. **INT8 是 BM1684X 上 KV 量化的极限档**：GDMA 的动态类型转换只支持到 i8→F16，INT4 动态 KV 无法通过编译（后端闭源库缺 i4 搬运）。
2. **INT8 缓存 + GDMA 动态反量化换显存减半**：KV 以 INT8 存放、搬运时转回 F16 计算，PPL 10.27，接近旋转量化 SOTA。
3. **H2O 可纯运行时落地**：不改 bmodel/编译器，仅靠 attention_mask + 双遍 prefill。
4. **512 短窗口是 H2O 的边界**：20% 预算 PPL 23.04；4090 实验显示 2048 窗口 + 50% 预算才接近无损（10.61）。
5. **KV 幅度代理在短窗口更稳**：同口径下 TPU 23.04，显著优于 4090 用真实注意力分数的 118.38。

## 7. 已知问题

- **短前缀 logits 异常**：前缀 < 约 225 token 时 prefill 输出混乱（NLL ~20），≥230 正常；与 H2O 无关，标准评测（前缀 449–511）不受影响，根因待查。
- **双遍 prefill** 使延迟由 0.92s 增至 2.26s/位置。
- 后台长任务需用 `setsid script -q -c ...` 启动，避免被 `docker exec` 会话回收。
