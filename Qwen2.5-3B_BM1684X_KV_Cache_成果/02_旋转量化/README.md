# 旋转量化（Rotation Quantization）整理

本项目在 BM1684X 上复现并对比了四种**旋转量化**方案（QuaRot / SpinQuant / DFRot / GSR），目标是在 W4 权重量化下降低量化误差。所有 PPL 均为同一口径：**SEQLEN=512 / stride=256 / last-64 / 2457 位置**。

## 1. 为什么需要旋转

W4 量化最怕**离群值（outlier）**：少数通道的激活/权重数值远大于其他通道，按组统计的 scale 会被这些离群值撑大，导致其余数值量化精度严重损失。

正交旋转 `x' = x @ H`（H 为正交矩阵）在数学上**严格等价**——因为 `||x@H|| = ||x||`，且注意力/线性层的计算可以相应重参数化。但旋转会把能量"打散"到所有维度，使分布更接近高斯，从而显著降低 INT4 的量化误差。

**关键前提**：正交旋转本身不改变模型输出，所以它必须与"量化误差"配合才有收益——旋转后的权重/激活更容易被低比特表示。

## 2. 旋转的四个位置（QuaRot 的定义）

| 编号 | 位置 | 能否离线融合进权重 | 本项目是否实现 |
|---|---|---|---|
| **R1** | 全局残差流（embedding 输出 / 每层 block 输入 / lm_head 输入） | ✅ 可（需先吸收 RMSNorm 的 gamma） | ✅ |
| **R2** | RoPE 之后的 Q/K（head_dim 维） | ❌ 需在线（依赖位置） | 仅在 KV 量化分支中作为在线算子实现 |
| **R3** | SwiGLU 之后的 down_proj 输入 | ❌ 需在线 | ❌ |
| **R4** | V 支路（v_proj 输出旋转 + o_proj 逆旋转） | ✅ 可（含 bias） | ✅ |

> 离线融合 = 把旋转烧进权重，推理时零额外开销；在线旋转 = 在计算图中插入旋转算子，有额外算力/带宽成本。BM1684X 的 bmodel 采用离线编译，因此只做可离线融合的子集。

## 3. R1 的数学（为什么必须先吸收 RMSNorm）

原始 RMSNorm：

```
y = RMSNorm(x) @ Wᵀ = (x * gamma / rms(x)) @ Wᵀ = (x / rms(x)) @ (W * gamma)ᵀ
```

即把 `gamma` 按输入维吸收进 `W`（`W_abs = W * gamma`），并令 `norm.weight = 1`。此后纯 RMSNorm 对正交旋转协变：

```
RMSNorm(x @ H) = RMSNorm(x) @ H
```

因为 `||x@H|| = ||x||`，rms 不变。于是可以对残差流施加 `x' = x @ H`，并同步变换各线性层：

| 张量 | 变换 |
|---|---|
| 输入侧线性层（q/k/v/gate/up） | `W' = W_abs @ H`（右乘 H） |
| 输出侧线性层（o/down） | `W' = Hᵀ @ W`（左乘 Hᵀ） |
| embedding | `E' = E @ H` |
| lm_head | `W' = (W * gamma_final) @ H` |

**踩坑（重要）**：Qwen2.5-3B-Instruct 的 `tie_word_embeddings=true`，embedding 与 lm_head 共享同一张量。但两者需要不同的变换（`E@H` vs `(E*g)@H`），同一张量无法同时满足。必须**先解绑**（clone 出独立 lm_head）再旋转，否则 lm_head 会被二次旋转，输出乱码。

代码：`code/quarot/apply_quarot_rotation.py` 中的 `_untie_lm_head()`。

## 4. R4 的数学（V 支路，含 bias）

```
value' = value @ H_v
W_v' = H_vᵀ @ W_v          # 左乘
b_v' = b_v @ H_v           # bias 也必须旋转（Qwen2.5 attention_bias=True）
W_o' = W_o @ H_v_o         # o_proj 右乘，抵消 V 端旋转（H_v_o 按 q 头数构造）
```

只旋转 V 支路是严格等价的：softmax(QKᵀ) 不受影响，V 的旋转在 O 投影端被精确抵消，同时保持 R1 的旋转输出。

## 5. 四种方案对比

### 5.1 QuaRot（NeurIPS 2024）

- **旋转矩阵**：R1 用随机符号翻转的 Sylvester Hadamard（正交、元素 ±1），R4 用固定 Hadamard；
- **实现子集**：R1 + R4（离线可融合的最大忠实子集）；
- **可选**：`--no-r1` 退化为"仅 R4"，用于与 GSR 做同口径对照；
- **代码**：`code/quarot/apply_quarot_rotation.py`

### 5.2 SpinQuant（ICLR 2025）

- **核心差异**：R1 不再用随机 Hadamard，而是**学习**得到——在 Stiefel 流形上用 Cayley SGD 优化正交矩阵；
- **训练必须带伪量化**：正交旋转严格等价，若不做量化，loss 对 R1 的梯度恒为 0；只有把 W4（group=64，对称）伪量化作用在"旋转后的权重"上，才能通过 STE 回传梯度；
- **R4**：固定随机 Hadamard，**种子必须与训练脚本一致**；
- **不学 R2/R3**（需在线，无法离线融合）；
- **显存设计**：基座权重常驻 CPU，每步只把单个"旋转+伪量化"后的权重搬到 GPU，3B 模型可在 8GB 显卡上训练；
- **代码**：`code/spinquant/optimize_spinquant_rotation.py`（训练）、`apply_spinquant_rotation.py`（融合）

### 5.3 DFRot（COLM 2025）

- **核心差异**：用正交 **Procrustes 变换（SVD 闭式解）** 迭代优化旋转矩阵，目标是最小化旋转后激活的量化误差；
- **融合方式**：与 QuaRot 的 R1 完全一致（吸收 gamma → 输入侧右乘 R → 输出侧左乘 Rᵀ → embedding/lm_head 右乘）；
- **数据**：校准数据在 CPU 生成，优化也在 CPU 完成；
- **代码**：`code/dfrot/optimize_procrustes_cpu.py`（优化）、`apply_dfrot_rotation.py`（融合）、`generate_calibration_cpu.py`（校准数据）

### 5.4 GSR（arXiv 2505.03810）

- **全称**：Grouped Sequency-arranged Rotation（分组 + 按 sequency 排序的旋转）；
- **做法**：对 Walsh-Hadamard 的行按**符号变化次数（sequency）**排序，低频在前，再按块对角方式作用于 V 支路；
- **严格等价的关键**：H 必须对所有注意力头一致（`H = I ⊗ H_head`，块对角）。这样 GQA 的 `repeat_kv` 把 KV 头展开成多个 Q 头后，仍用同一个 `H_head`，`V·H` 与 `O·Hᵀ` 精确抵消；
- **Q/K 支路**：默认关闭（需要与 RoPE 的 2×2 逐位旋转组合，构造复杂）；
- **MLP 支路**：不实现（单独旋转会破坏残差加和，非严格等价）；
- **为什么在 BM1684X 上值得做**：当前 W4 模型的激活没有明显离群值问题，旋转的收益主要在"让权重矩阵分布更均匀，降低按组统计的 INT4 量化误差"，而 V/O 旋转正好是权重空间的无损重参数化；
- **代码**：`code/gsr/apply_gsr_rotation.py`

## 6. 评测结果（2457 位置，同一口径）

| 方案 | 旋转内容 | PPL | 平均 NLL | 单次前向延迟 |
|---|---|---|---|---|
| **QuaRot** | R1（随机 Hadamard）+ R4 | **10.156** | 2.318 | 0.562 s |
| **GSR** | V 支路分组 sequency 旋转 | **10.341** | 2.336 | 0.724 s |
| **SpinQuant** | R1（学习）+ R4（固定） | **10.424** | 2.344 | 0.638 s |
| **DFRot** | R1（Procrustes 学习） | **10.759** | 2.376 | 0.581 s |
| 混合精度 mixed | 非旋转（部分层 INT4） | 10.301 | 2.332 | 0.552 s |
| k4pc（对照） | R2 在线 + K INT4 伪量化 | 21.449 | 3.066 | 1.091 s |
| k8pc（KV 量化方案） | R2 在线 + K/V INT8 量化缓存 | 10.270 | 2.329 | 0.921 s |

结论：

1. **四种旋转方案都能把 W4 PPL 控制在 10.16–10.76**，差异不大，说明旋转本身有效；
2. **QuaRot（随机 Hadamard R1 + R4）在本项目最优**（10.156），且离线融合、零推理开销；
3. **SpinQuant 学习的 R1 没有超过随机 Hadamard**（10.424 vs 10.156）——训练步数（100 步）、数据规模有限，学习收益未完全体现；
4. **GSR 只旋转 V 支路**即可接近最优（10.341），是改动面最小的方案；
5. **DFRot 的 Procrustes 优化**在该配置下略逊（10.759）；
6. **k4pc（K INT4 伪量化）PPL 21.449**，明显不可用；k8pc（INT8 KV 量化缓存）10.270 接近旋转方案，是 KV 压缩的可行路线。

## 7. KV 量化中的在线旋转（k8pc / k4pc）

除上述离线旋转外，`code/export_onnx_layer.py` 在 KV 量化分支中还做了一次**在线 FWHT 旋转**：

- 对 RoPE 之后的 **Q/K** 做 Hadamard 旋转（Q 同步旋转，QKᵀ 不变），V 不旋转；
- 目的：平滑 K 的离群值，使 INT8 per-channel 量化更稳定；
- 该旋转作为计算图内的算子存在（无法融合进权重，因为依赖位置），但仍可编译进 bmodel；
- `k8_pc` 模式：cache 存 INT8 + per-channel scale；`k4_pc` 模式：仅伪量化验证精度。

详见 `../03_KV_Cache量化/docs/03_K8V8_INT8_KV实现说明.md`。

## 8. 统一工作流

四种方案共用同一套流程（各目录下的 `run_*_workflow.sh`）：

```
1. 解绑 lm_head（tie_word_embeddings → False）
2. 吸收 RMSNorm 的 gamma 进线性层（norm.weight = 1）
3. 施加旋转（R1 / 可选 R4）
4. --verify：端到端数值校验（旋转前后输出一致）
5. 导出 ONNX（block 粒度）
6. llm_convert 编译为 bmodel
7. 用 eval_ppl.py 评测（2457 位置）
```

关键注意点：

- 融合时必须**先解绑 lm_head**，否则二次旋转导致乱码；
- R4 的 v_proj **bias 必须一起旋转**；
- SpinQuant 的 R4 种子必须与训练时一致；
- 旋转矩阵文件（`R.pt` / `R1.npy`）属大文件，未纳入本文件夹，需从容器 `/workspace/qwen_spinquant/rotation/` 或 `/workspace/qwen_dfrot/rotation/` 获取。

## 9. 代码文件索引

| 目录 | 文件 | 作用 |
|---|---|---|
| `code/quarot/` | `apply_quarot_rotation.py` | R1（随机 Hadamard）+ R4 融合，含解绑/校验 |
| | `export_onnx.py` | 旋转后模型导出 ONNX |
| | `run_quarot_workflow.sh` | 全流程脚本 |
| `code/spinquant/` | `optimize_spinquant_rotation.py` | Cayley SGD 学习 R1（含 W4 伪量化 STE） |
| | `apply_spinquant_rotation.py` | 学习矩阵 + 固定 R4 融合 |
| | `export_onnx.py` / `run_spinquant_workflow.sh` | 导出与流程 |
| `code/dfrot/` | `optimize_procrustes_cpu.py` | Procrustes/SVD 迭代优化旋转 |
| | `apply_dfrot_rotation.py` | 融合旋转 |
| | `generate_calibration_cpu.py` | CPU 生成校准数据 |
| | `export_onnx.py` / `run_dfrot_workflow.sh` | 导出与流程 |
| `code/gsr/` | `apply_gsr_rotation.py` | V 支路分组 sequency 旋转 |
| | `export_onnx.py` / `run_gsr_workflow.sh` | 导出与流程 |
| | `verify_onnx_k4pc.py` | k4pc ONNX 数值校验 |
| `code/export_onnx_layer.py` | — | KV 量化分支的在线 Q/K 旋转（k8pc/k4pc） |

