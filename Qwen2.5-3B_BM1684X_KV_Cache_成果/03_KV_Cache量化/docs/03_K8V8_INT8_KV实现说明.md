# K8V8（k8pc）—— INT8 KV Cache 量化（GDMA 动态反量化）实现说明

## 1. 一句话本质

**KV 以 INT8 形式存放，读取时由 GDMA 在搬运链路中动态转回 F16。**

需要澄清一个常见误解：这**不是**"INT8 真存储后由 INT8 矩阵直接计算"。BM1684X 的 GDMA 动态类型转换只支持到 **i8 → F16**，所以 KV 缓存按 INT8 存放省一半显存，但每次读取都要在搬运过程中完成类型转换与 per-channel scale 反量化，再送入 MatMul 计算。

## 2. 为什么是 INT8，而不是 INT4

| 位宽 | 动态 KV 存储 | 原因 |
|---|---|---|
| INT8 | 可行 | GDMA（芯片搬运引擎）原生支持 i8 动态搬运与 i8→F16 类型转换，全流程编译/推理正常 |
| INT4 | 不可行 | 后端闭源库 `libbackend_1684x.so` 未实现 i4 的 GDMA 搬运，动态张量在 codegen 阶段崩溃；探针实验、后端符号统计、TPU-MLIR 源码三方面均已确认 |

- BM1684X 的 **W4A16 权重**能落地，是因为权重是**静态张量**，编译期离线量化，走 `a16_matmul` 内部反量化，不经过 GDMA 动态搬运；
- KV Cache 是**动态张量**，每步都要写入，必须走 GDMA，所以 INT4 走不通。
- 结论：**INT8 是 BM1684X 上 KV 量化的极限档位**（GDMA 动态类型转换上限为 F16，没有 INT4 的通路）。

## 3. 量化粒度（来自 KIVI 的启示）

| 张量 | 粒度 | 说明 |
|---|---|---|
| K | **per-channel**（每个 head_dim 通道一个 scale） | K 在少数固定通道存在显著离群值，按通道量化能保住精度 |
| V | **per-channel**（每个 head_dim 通道一个 scale） | 当前实现与 K 同构；KIVI 原文建议 per-token，本项目在 TPU 上采用 per-channel 更易映射 |
| 对称性 | 对称量化 | 8bit 下对称/非对称差异可忽略；工具链 INT8 路径即对称 scale-only |

**踩坑记录**：最早按注意力头（head-wise）分组量化 K，PPL 直接崩到 97；改成 per-channel 后降到 15.73，最终 INT8 per-channel 稳定在 10.27。

**旋转**：k8_pc 模式下 K 在量化前做 FWHT（哈达玛）旋转（Q 同步旋转，QKᵀ 不变），用于平滑离群值；V 不旋转。

## 4. 三层改动

### 4.1 ONNX 导出层（`code/export_onnx_layer.py`）

- 新增参数 `--kv_quant_mode {none, k4_pc, k8_pc}`；
- `k8_pc` 分支：
  - prefill：`quantize_k8()` 自算 per-channel scale，K/V 量化为 INT8 写入 cache，同时把 `scale_k/scale_v`（形状 `[head_dim]`）作为额外输出；
  - decode：历史 K/V 先 `dequantize_k8()` 反量化参与注意力；新 token 用 **prefill 确定的固定 scale** 量化后写 cache（KIVI 的流式方式）；
  - 缓存张量布局为 `[batch, seq, kv_heads, head_dim]` 的 INT8。
- 关键函数：`quantize_k8` / `quantize_k8_s` / `dequantize_k8`，均位于 `export_onnx_layer.py`。

### 4.2 bmodel 编译层

- `prefill_block` 输出张量：`1 + 36×2 + 36×2 = 145`（hidden + past_k/v + scale_k/v）；
- `decode_block` 输入张量：`3 + 36×2 + 36×2 = 147`（hidden/pos/mask + history_k/v + scale_k/v）；
- `chat.cpp` 通过张量数量自动识别模式（145/147 → k8pc；73/75 → k4pc 伪量化）。

### 4.3 C++ 推理端（`code/chat.cpp`）

- prefill 后把 `scale_k/scale_v` 从 prefill 输出 d2d/转换后写入 decode 输入，此后**全程固定**；
- 注意：prefill 输出的 scale 与 decode 输入的 dtype 不一致，必须转换后再写入，否则只拷一半，scale 错误会导致反量化乱码；
- KV 缓存按 INT8 字节数计算偏移：`kv_bytes = 2 heads × 128 dim × 1 B = 256 B/token/层`（F16 为 512 B）。

## 5. 收益与代价

| 指标 | 结果 |
|---|---|
| KV 缓存显存 | **减半**（INT8 vs F16） |
| PPL（标准口径 2457 位置） | **10.27**（k4pc 伪量化为 21.45–28.14 且不省显存） |
| W4 量化模型横向对比 | 接近 QuaRot（10.16），优于 GSR（10.34） |
| decode 开销 | 每次读取 KV 都需经 GDMA 做 i8→F16 转换与 per-channel scale 反量化，带宽/算力高于纯 F16 缓存 |

> 代价说明：省的是显存，付出的是搬运链路上的类型转换与反量化开销，属于"用带宽换显存"的权衡；长上下文场景下仍然划算。

## 6. 关键文件与接口

| 文件 | 作用 |
|---|---|
| `code/export_onnx_layer.py` | 导出带 INT8 KV 的 ONNX（`--kv_quant_mode k8_pc`） |
| `code/chat.cpp` | 推理端：k8pc 模式识别、scale 搬运、KV 偏移、logits 接口 |
| `code/eval_ppl.py` / `code/eval_ppl_h2o.py` | 标准 PPL 评测脚本 |

