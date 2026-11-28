# Qwen2.5-3B 在 BM1684X 上的量化与 KV Cache 优化成果

本仓库汇总 **Qwen2.5-3B-Instruct 在算能 BM1684X（SC7-HP75）平台上的量化与 KV Cache 优化**工作，按三个方向分类整理：

| 方向 | 内容 | 入口 |
|---|---|---|
| **1. 混合精度量化** | 用 cos + KL 双指标筛选敏感层，365 层 F16 保护 + 其余 W4BF16；PPL 10.301 | [01_混合精度量化](01_混合精度量化/README.md) |
| **2. 旋转量化** | QuaRot / SpinQuant / DFRot / GSR 四种正交旋转方案，PPL 10.156–10.759 | [02_旋转量化](02_旋转量化/README.md) |
| **3. KV Cache 量化与压缩** | K8V8（INT8 量化 KV + GDMA 动态反量化）+ H2O（token 驱逐），PPL 10.27 / 23.04 | [03_KV_Cache量化](03_KV_Cache量化/README.md) |

> **仓库体积说明**：本仓库仅包含源码、文档与评测结果（约 650 KB）。
> bmodel 权重（2–4 GB）、`chat.so`、ONNX、旋转矩阵（`R.pt`/`R1.npy`）以及 tokenizer 大文件均**未包含**，获取方式见 [config/README.md](config/README.md)，`.gitignore` 已排除这些文件。

---

## 1. 资源清单

### 1.1 硬件

| 项目 | 配置 |
|---|---|
| 加速卡 | 算能 BM1684X（SC7-HP75），单卡推理（dev0/dev1） |
| 服务器 | 内网 BM1684X 服务器上的推理容器（地址与账号信息已脱敏） |
| 显存 | 单卡 14678 MB（bm-smi 口径） |

### 1.2 模型

| 用途 | 模型 / 文件 | 大小 |
|---|---|---|
| 原始模型 | Qwen2.5-3B-Instruct（Qwen2ForCausalLM，36 层，hidden 2048，16 头 / 2 KV 头，vocab 151936，`tie_word_embeddings=true`） | 约 6.1 GB（BF16） |
| K8V8 量化模型（主用） | `qwen2.5-3b-k8pc-w4f16-seq512-1dev-dedup.bmodel` | 2.35 GB |
| 混合精度模型 | `qwen2.5-3b-mixed-f16-int4-seq512-1dev.bmodel` | 3.86 GB |
| INT8 对照模型 | `qwen2.5-3b-instruct_w8bf16_seq512_bm1684x_1dev_static_20260728_234636.bmodel` | 3.30 GB |
| INT4 对照模型 | `qwen2.5-3b-instruct_w4bf16_seq512_bm1684x_1dev_static_20260721_225858.bmodel` | 2.15 GB |

- 所有 bmodel 均为 **静态 SEQLEN=512、单卡（1dev）** 结构。
- `k8pc` 版 bmodel 签名：`prefill_block` 输出 145 个张量（73 + 36×2 个 scale），`decode_block` 输入 147 个张量（75 + 36×2 个 scale），推理代码据此自动识别模式。
- 模型配置见 [config/](config/)（仅保留小体积 json；tokenizer 大文件已移除，说明见 [config/README.md](config/README.md)）。

### 1.3 数据集

| 用途 | 数据集 | 文件 |
|---|---|---|
| PPL 评测（所有方向统一口径） | WikiText-2 test | `/workspace/qwen_ppl_test/wikitext-2_test.txt`（容器内） |
| 校准（DFRot） | WikiText-2 train 子集（CPU 生成） | 见 `02_旋转量化/code/dfrot/generate_calibration_cpu.py` |
| 生成速度 / 质量抽测 | 自建 5 个中文问题（北京介绍 / 算术 / 机器学习 / 春天诗句 / 量子计算） | 见 `03_KV_Cache量化/code/bench_gen.py` |

### 1.4 软件环境

| 组件 | 版本 / 说明 |
|---|---|
| 推理运行时 | SOPHON SDK（libsophon / bmrt），`LD_LIBRARY_PATH=/opt/sophon/libsophon-current/lib` |
| Python | 3.10.12（容器内） |
| 绑定方式 | C++ 经 pybind11 编译为 `chat.cpython-310-x86_64-linux-gnu.so`，Python `import chat` |
| 编译器 | TPU-MLIR 1.27（`model_transform.py` / `model_deploy.py` / `llm_convert.py`） |
| 评测口径 | 滑窗 SEQLEN=512 / stride=256 / 每窗口评估最后 64 位置（last-64），max_tokens=10000 → 2457 个位置 |

---

## 2. 目录结构

```
Qwen2.5-3B_BM1684X_KV_Cache_成果/
├── README.md                          # 本文件：总览 + 资源清单
├── .gitignore                         # 排除 bmodel/so/onnx/pt 等大文件
├── config/                            # 模型小体积配置（tokenizer 大文件已移除）
│
├── 01_混合精度量化/
│   ├── README.md                      # 方法、结果、复现流程
│   ├── code/                          # 导出/编译脚本 + qtable（365/530 层）
│   ├── docs/参考_INT8_vs_INT4性能对比.md
│   └── results/ppl_mixed.json         # PPL 10.301，2457 位置
│
├── 02_旋转量化/
│   ├── README.md                      # 原理、四种方案对比、公式、踩坑
│   ├── code/
│   │   ├── quarot/                    # R1（随机 Hadamard）+ R4
│   │   ├── spinquant/                 # 学习 R1（Cayley SGD）+ 固定 R4
│   │   ├── dfrot/                     # Procrustes 优化 R1
│   │   └── gsr/                       # V 支路分组 sequency 旋转
│   └── results/                       # ppl_quarot/gsr/spinquant/dfrot.json
│
└── 03_KV_Cache量化/
    ├── README.md                      # K8V8 + H2O 总览与结果
    ├── docs/                          # H2O 论文解读（简版/详版）、K8V8 实现、TPU 集成
    ├── code/                          # chat.cpp、eval_ppl*.py、export_onnx_layer.py 等
    └── results/                       # ppl_k8pc_*.json、ppl_k4pc.json
```

---

## 3. 核心结果（统一口径：2457 位置）

### 3.1 混合精度量化

| 指标 | 数值 |
|---|---|
| 敏感层 | 交集 365 层（cos ∩ KL）F16；并集 530 层可选 |
| PPL | **10.301** |
| 平均 NLL | 2.332 |
| 单次前向延迟 | 0.552 s |
| bmodel 体积 | 3.86 GB |

详见 [01_混合精度量化/README.md](01_混合精度量化/README.md)。

### 3.2 旋转量化（W4 权重）

| 方案 | 旋转内容 | PPL | 单次前向延迟 |
|---|---|---|---|
| **QuaRot** | R1（随机 Hadamard）+ R4 | **10.156** | 0.562 s |
| **GSR** | V 支路分组 sequency 旋转 | **10.341** | 0.724 s |
| **SpinQuant** | R1（学习）+ R4（固定） | **10.424** | 0.638 s |
| **DFRot** | R1（Procrustes 学习） | **10.759** | 0.581 s |
| k4pc（对照） | R2 在线 + K INT4 伪量化 | 21.449 | 1.091 s |

详见 [02_旋转量化/README.md](02_旋转量化/README.md)。

### 3.3 KV Cache 量化与压缩

| 配置 | PPL | KV 显存 | 单次前向延迟 |
|---|---|---|---|
| 未量化 KV（参考） | 10.83 | 1x | — |
| **K8V8 基线（k8pc）** | **10.27** | **2x 缩减** | 0.921 s |
| **K8V8 + H2O（20% 预算）** | **23.04** | **约 10x 缩减** | 2.259 s |
| k4pc（K INT4 伪量化，对照） | 21.45 | 1x（伪量化不省显存） | 1.091 s |

详见 [03_KV_Cache量化/README.md](03_KV_Cache量化/README.md)。

### 3.4 4090 上的 H2O 方法验证（真实注意力打分）

| 窗口 / 预算 | PPL |
|---|---|
| 2048 窗口 / 全缓存 | 9.85 |
| 2048 窗口 / 50% 预算 | 10.61 |
| 2048 窗口 / 20% 预算 | 15.60 |
| 512 窗口 / 20% 预算 | 118.38（严重退化） |

- 8192 上下文下 KV 显存 288 MB → 3.59 MB（约 80x），TPS 13.90 vs 13.75（几乎无损）。
- INT8 KV 量化单独几乎无损（9.8452 → 9.8600，+0.15%）；与 20% 驱逐叠加后 15.58，与纯驱逐一致（正交、无干扰）。

### 3.5 纯 INT8 vs 纯 INT4 推理速度（选型参考）

| 指标 | INT8（W8BF16） | INT4（W4BF16） | 差距 |
|---|---|---|---|
| 首 Token 延迟 | 0.416 s | 0.410 s | 几乎相同 |
| 每 Token 时延 | 0.082 s | 0.054 s | INT4 快约 1.5x |
| 生成 TPS | ~12.1 | ~18.7 | INT4 快约 1.55x |
| 模型显存 | 3434 MB | 2110 MB | INT4 省约 1.3 GB |

逐问题明细见 [01_混合精度量化/docs/参考_INT8_vs_INT4性能对比.md](01_混合精度量化/docs/参考_INT8_vs_INT4性能对比.md)。

---

## 4. 快速复现

三个方向的完整命令见各自 README。公共前置：

```bash
export LD_LIBRARY_PATH=/opt/sophon/libsophon-current/lib
```

| 方向 | 入口命令 |
|---|---|
| 混合精度 | `bash 01_混合精度量化/code/step1_export_onnx.sh` → `step2_compile_f16_int4.sh` |
| 旋转量化 | `bash 02_旋转量化/code/quarot/run_quarot_workflow.sh`（其余方案同理） |
| KV Cache | `python3 03_KV_Cache量化/code/eval_ppl_h2o.py ...`（见 03 目录 README） |

---

## 5. 关键结论

1. **三条路线精度接近、可互补**：旋转量化（10.156）、混合精度（10.301）、K8V8（10.270）都能把 W4 级量化的 PPL 控制在 10.2–10.3；k4pc（21.45）不可用。
2. **INT8 是 BM1684X 上 KV 量化的极限档位**：GDMA 的动态类型转换只支持到 i8→F16，INT4 动态 KV 无法通过编译（后端闭源库缺 i4 搬运实现）。
3. **K8V8 用 INT8 量化缓存 + GDMA 动态反量化换显存减半**：KV 以 INT8 存放，搬运时转回 F16 参与计算，PPL 10.27。
4. **H2O 可纯运行时落地**：不改 bmodel / 编译器，仅通过 attention_mask 与双遍 prefill 实现 token 驱逐，20% 预算下 KV 再缩约 5x。
5. **短窗口是 H2O 的边界**：512 窗口 + 20% 预算 PPL 23.04；4090 实验表明 2048 窗口 + 50% 预算才能接近无损（10.61）。
6. **代理分数在短窗口反而更稳**：TPU 用 KV 幅度和代替 attention 分数，512 窗口同口径下 23.04，显著优于 4090 用真实注意力分数的 118.38。
7. **旋转可零成本部署**：QuaRot 的 R1（随机 Hadamard）+ R4 完全离线融合进权重，推理无额外开销；SpinQuant 学习的 R1 在本项目配置下未超过随机 Hadamard。
8. **旋转必须先解绑共享权重**：Qwen2.5-3B 的 embedding/lm_head 共享，不先 clone 会导致 lm_head 二次旋转、输出乱码。

---

## 6. 已知问题

- **TPU 侧短前缀 logits 异常**：前缀长度 < 约 225 token 时 prefill 输出明显混乱（NLL 从 ~1 跳到 ~20），≥230 正常；与 H2O 无关，标准评测（前缀 449–511）不受影响，根因待查。
- **H2O 双遍 prefill**：延迟由 0.92 s 增至 2.26 s/位置，属于 prefill 一次性成本。
- **后台评测进程**：`docker exec` 会话退出可能回收子进程，需用 `setsid + script`（分配 pty）方式启动长任务。
- **混合精度与旋转未叠加验证**：两者理论上正交（敏感层 F16 + 其余层旋转后 W4），本项目未做组合实验。
