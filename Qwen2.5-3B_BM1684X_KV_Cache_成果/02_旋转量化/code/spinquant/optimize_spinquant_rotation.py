# -*- coding: utf-8 -*-
"""
SpinQuant 复现脚本 —— 学习残差流旋转矩阵 R1 (Cayley SGD on Stiefel 流形)
========================================================================
论文: SpinQuant: LLM Quantization with Learned Rotations (ICLR 2025)
参考: https://github.com/facebookresearch/SpinQuant

一、与官方实现的取舍 (针对算能 BM1684X W4A16 离线部署)
------------------------------------------------------------
  官方学习 R1 (残差流, hidden_size) + R2 (RoPE 后 Q/K, head_dim)。
  - R2 必须在 RoPE 之后"在线"施加, 无法离线融合进 bmodel; 且其唯一
    收益是 KV-cache 量化, 而我们 KV-cache 为 BF16, 故不学 R2。
  - R3 (down_proj 输入, SwiGLU 后) 同样需在线, 离线流水线不做。
  - R4 (V 支路 + o_proj 逆旋转) 可离线融合, 用固定随机 Hadamard
    (与 QuaRot 复现保持一致, 种子须与 apply 脚本一致), 不参与学习。

  因此本脚本学习的可部署子集 = R1 (learned) + R4 (fixed)。
  与 QuaRot 复现 (R1 random + R4 fixed) 的唯一差异就是 R1 是否学习,
  对照口径干净。

二、为什么训练必须带伪量化
------------------------------------------------------------
  正交旋转是严格等价变换: 若不做任何量化, 前向输出与 R1 无关,
  loss 对 R1 的梯度恒为 0。只有引入权重量化误差 (这里按部署口径
  W4, group=64, 对称), 且让量化作用在"R1 旋转后的权重"上, loss 才
  依赖 R1, 才能通过直通估计 (STE) 回传梯度并在 Stiefel 流形上优化。
  用 --self_test 可验证: 关闭伪量化时梯度应为 0 (等价性自检)。

三、显存设计 (8GB 显卡可跑 3B)
------------------------------------------------------------
  基座权重常驻 CPU 内存; 每步把"旋转+伪量化后的权重"以 bf16 组装到
  GPU 上, 用 torch.func.functional_call 跑标准 HF 前向 (RoPE/GQA/
  attention 全走官方实现)。旋转+伪量化用自定义 autograd Function:
  前向只临时搬运单个权重张量, 反向重算, 不保存 fp32 权重副本,
  显存峰值 ≈ 一份 bf16 权重 + 激活。

四、用法 (在租用的 GPU 机器上)
------------------------------------------------------------
  python optimize_spinquant_rotation.py \
      --model_path /path/to/Qwen2.5-3B-Instruct \
      --output_rotation_path ./spinquant_rotation \
      --data_file /path/to/wikitext-2-train.txt \
      --seq_len 1024 --max_steps 100 --lr 1.5 --device cuda

  建议 nohup 后台运行:
  nohup python optimize_spinquant_rotation.py ... > spin_train.log 2>&1 &
"""

import argparse
import os
import math

import torch
from torch.func import functional_call


# ======================================================================
# 1) Sylvester Hadamard + 随机符号翻转 (初始化 R1 / 固定 R4)
# ======================================================================

def sylvester_hadamard(n):
    """迭代构造 n x n Sylvester Hadamard (n 为 2 的幂)。"""
    H = torch.tensor([[1.0]])
    while H.shape[0] < n:
        H = torch.cat([torch.cat([H, H], dim=1), torch.cat([H, -H], dim=1)], dim=0)
    return H


def random_hadamard_matrix(dim, seed=0):
    """归一化随机化 Hadamard: R = diag(±1) @ H / sqrt(dim), 满足 R R^T = I。"""
    H = sylvester_hadamard(dim) / math.sqrt(dim)
    g = torch.Generator().manual_seed(seed)
    d = torch.randint(0, 2, (dim,), generator=g).float() * 2 - 1
    return torch.diag(d) @ H


# ======================================================================
# 2) 旋转 + W4(group=64) 对称伪量化 的自定义 autograd (STE)
# ======================================================================

def _quant_w4(w, group_size):
    """对称 INT4 ([-8,7]) 分组伪量化, 输入输出均为 [out, in] fp32。"""
    out_f, in_f = w.shape
    assert in_f % group_size == 0, f"in_features {in_f} 不能被 group_size {group_size} 整除"
    w_g = w.view(out_f, in_f // group_size, group_size)
    scale = w_g.abs().amax(dim=-1, keepdim=True).clamp(min=1e-9) / 7.0
    q = torch.round(w_g / scale).clamp(-8, 7)
    return (q * scale).view(out_f, in_f)


class RotQuant(torch.autograd.Function):
    """对单个权重做 "旋转 -> W4 伪量化", 梯度经 STE 回传到 R1。

    mode='right': W' = Q((W * g) @ R1)   输入侧线性层 / embedding / lm_head
                  (g=None 时不吸收 gamma; quant=False 时不量化, 用于 embedding)
    mode='left' : W' = Q(R1^T @ W)       输出侧线性层 (o_proj / down_proj)

    W_cpu / g_cpu 为常驻 CPU 的基座权重 (已含 R4 融合), 前向/反向按需搬运,
    避免在显存中保存 fp32 副本。
    """

    @staticmethod
    def forward(ctx, R1, W_cpu, g_cpu, mode, quant, group_size, device, out_dtype):
        ctx.W_cpu = W_cpu
        ctx.g_cpu = g_cpu
        ctx.mode = mode
        ctx.group_size = group_size
        ctx.device = device

        W = W_cpu.to(device=device, dtype=torch.float32)
        if mode == "right":
            A = W if g_cpu is None else W * g_cpu.to(device=device, dtype=torch.float32)
            C = A @ R1
        else:  # left
            C = R1.t() @ W
        if quant:
            C = _quant_w4(C, group_size)
        return C.to(out_dtype)

    @staticmethod
    def backward(ctx, grad_out):
        # STE: 伪量化梯度直通
        grad = grad_out.to(dtype=torch.float32, device=ctx.device)
        W = ctx.W_cpu.to(device=ctx.device, dtype=torch.float32)
        if ctx.mode == "right":
            if ctx.g_cpu is not None:
                A = W * ctx.g_cpu.to(device=ctx.device, dtype=torch.float32)
            else:
                A = W
            grad_R1 = A.t() @ grad          # C = A @ R1  =>  dR1 = A^T @ dC
        else:
            grad_R1 = W @ grad.t()          # C = R1^T @ W =>  dR1 = W @ dC^T
        return grad_R1, None, None, None, None, None, None, None


# ======================================================================
# 3) SGDG 优化器 (Stiefel 流形上的 SGD, Cayley 变换保正交)
#    移植自官方 train_utils/optimizer.py, 改为设备无关
# ======================================================================

def _unit(v, dim=1, eps=1e-8):
    vnorm = v.norm(p=2, dim=dim, keepdim=True)
    return v / vnorm.add(eps), vnorm


def _matrix_norm_one(W):
    return torch.abs(W).sum(dim=0).max()


def _cayley_loop(X, W, tan_vec, t):
    Y = X + t * tan_vec
    for _ in range(5):
        Y = X + t * torch.matmul(W, 0.5 * (X + Y))
    return Y.t()


def _qr_retraction(tan_vec):
    q, r = torch.linalg.qr(tan_vec.t())
    d = torch.diag(r, 0)
    ph = d.sign()
    q = q * ph.expand_as(q)
    return q.t()


_EPS = 1e-8


class SGDG(torch.optim.Optimizer):
    """Stiefel 流形 SGD (Cayley)。stiefel=True 时按流形更新保正交。"""

    def __init__(self, params, lr, momentum=0, stiefel=False):
        defaults = dict(lr=lr, momentum=momentum, stiefel=stiefel)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = closure() if closure is not None else None
        for group in self.param_groups:
            momentum = group["momentum"]
            stiefel = group["stiefel"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad.data.view(p.size(0), -1)
                unity, _ = _unit(p.data.view(p.size(0), -1))
                if stiefel and unity.size(0) <= unity.size(1):
                    if torch.rand(1).item() < 0.01:  # 周期性 QR 收缩, 抑制数值漂移
                        unity = _qr_retraction(unity)
                    lr = group["lr"]
                    state = self.state[p]
                    if "momentum_buffer" not in state:
                        state["momentum_buffer"] = torch.zeros_like(g.t())
                    V = state["momentum_buffer"]
                    V = momentum * V - g.t()
                    MX = torch.mm(V, unity)
                    XMX = torch.mm(unity, MX)
                    XXMX = torch.mm(unity.t(), XMX)
                    W_hat = MX - 0.5 * XXMX
                    W = W_hat - W_hat.t()
                    t = 0.5 * 2 / (_matrix_norm_one(W) + _EPS)
                    alpha = min(t, lr)
                    p_new = _cayley_loop(unity.t(), W, V, alpha)
                    V_new = torch.mm(W, unity.t())
                    p.data.copy_(p_new.view(p.size()))
                    V.copy_(V_new)
                else:
                    p.data.add_(g.view(p.size()), alpha=-group["lr"])
        return loss


# ======================================================================
# 4) 基座权重管理: 解绑 lm_head + R4 固定融合 + 权重转存 CPU
# ======================================================================

def _untie_lm_head(model):
    emb_w = model.model.embed_tokens.weight
    lm_w = model.lm_head.weight
    if emb_w.data_ptr() == lm_w.data_ptr():
        print("[setup] 检测到 embedding/lm_head 共享, 解绑 lm_head ...")
        model.lm_head.weight = torch.nn.Parameter(lm_w.clone())
        if hasattr(model.config, "tie_word_embeddings"):
            model.config.tie_word_embeddings = False


def apply_r4_fixed(model, seed=0):
    """R4: V 支路固定随机 Hadamard 旋转 + o_proj 逆旋转 (含 v_proj bias)。"""
    cfg = model.config
    head_dim = getattr(cfg, "head_dim", cfg.hidden_size // cfg.num_attention_heads)
    n_kv, n_q = cfg.num_key_value_heads, cfg.num_attention_heads
    dtype = next(model.parameters()).dtype
    H_head = random_hadamard_matrix(head_dim, seed=seed).to(dtype)
    R_v = torch.kron(torch.eye(n_kv, dtype=dtype), H_head)
    R_o = torch.kron(torch.eye(n_q, dtype=dtype), H_head)
    R_v32, R_o32 = R_v.float(), R_o.float()
    with torch.no_grad():
        for block in model.model.layers:
            v_proj, o_proj = block.self_attn.v_proj, block.self_attn.o_proj
            # CPU 上 bf16 matmul 会走慢速单线程路径, 统一用 fp32 计算再转回
            v_proj.weight.copy_((R_v32.t() @ v_proj.weight.float()).to(dtype))
            if v_proj.bias is not None:
                v_proj.bias.copy_((v_proj.bias.float() @ R_v32).to(dtype))
            o_proj.weight.copy_((o_proj.weight.float() @ R_o32).to(dtype))
    print(f"[setup] R4 固定 Hadamard 融合完成 (head_dim={head_dim}, seed={seed})")


def stash_weights_cpu(model):
    """把参与 R1 变换的权重转存到 CPU dict, 随后模块内的显存副本会被清空。

    返回 store: {name: cpu_tensor}。biases 等小张量保留在模块内 (GPU)。
    """
    store = {}
    backbone = model.model
    store["model.embed_tokens.weight"] = backbone.embed_tokens.weight.data.cpu()
    for i, layer in enumerate(backbone.layers):
        attn, mlp = layer.self_attn, layer.mlp
        pre = f"model.layers.{i}"
        store[f"{pre}.input_layernorm.weight"] = layer.input_layernorm.weight.data.cpu()
        store[f"{pre}.post_attention_layernorm.weight"] = \
            layer.post_attention_layernorm.weight.data.cpu()
        for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
            store[f"{pre}.self_attn.{name}.weight"] = getattr(attn, name).weight.data.cpu()
        for name in ("gate_proj", "up_proj", "down_proj"):
            store[f"{pre}.mlp.{name}.weight"] = getattr(mlp, name).weight.data.cpu()
    store["model.norm.weight"] = backbone.norm.weight.data.cpu()
    store["lm_head.weight"] = model.lm_head.weight.data.cpu()
    return store


def empty_module_params(model, store_keys, device):
    """清空已转存权重的显存占用 (functional_call 会用我们组装的权重替代)。

    只清空 store 中存在的参数名; bias 等未转存参数必须原样保留,
    前向时 functional_call 会直接使用模块内的这些张量。
    """
    store_set = set(store_keys)
    for name, p in model.named_parameters():
        if name in store_set:
            p.data = torch.empty(0, dtype=p.dtype, device=device)


# ======================================================================
# 5) 组装 "R1 旋转 + 伪量化" 后的权重字典 (供 functional_call)
# ======================================================================

def build_rotated_params(store, cfg, R1, group_size, do_quant, device, out_dtype):
    """按部署一致的公式组装全部权重 (梯度经 RotQuant 连到 R1)。"""
    def rq(W_cpu, g_cpu, mode, quant):
        return RotQuant.apply(R1, W_cpu, g_cpu, mode, quant, group_size, device, out_dtype)

    n_layers = cfg.num_hidden_layers
    params = {}
    # embedding: E @ R1, 不量化 (部署中 embedding 为 BF16)
    params["model.embed_tokens.weight"] = rq(store["model.embed_tokens.weight"], None, "right", False)

    for i in range(n_layers):
        pre = f"model.layers.{i}"
        g1 = store[f"{pre}.input_layernorm.weight"]
        g2 = store[f"{pre}.post_attention_layernorm.weight"]
        # 输入侧: 吸收 gamma 后右乘 R1, 再 W4 伪量化
        for name in ("q_proj", "k_proj", "v_proj"):
            params[f"{pre}.self_attn.{name}.weight"] = \
                rq(store[f"{pre}.self_attn.{name}.weight"], g1, "right", do_quant)
        for name in ("gate_proj", "up_proj"):
            params[f"{pre}.mlp.{name}.weight"] = \
                rq(store[f"{pre}.mlp.{name}.weight"], g2, "right", do_quant)
        # 输出侧: 左乘 R1^T, 再 W4 伪量化 (基座权重已含 R4 融合)
        params[f"{pre}.self_attn.o_proj.weight"] = \
            rq(store[f"{pre}.self_attn.o_proj.weight"], None, "left", do_quant)
        params[f"{pre}.mlp.down_proj.weight"] = \
            rq(store[f"{pre}.mlp.down_proj.weight"], None, "left", do_quant)
        # RMSNorm 置纯归一化 (gamma 已吸收)
        params[f"{pre}.input_layernorm.weight"] = torch.ones(
            g1.shape, dtype=out_dtype, device=device)
        params[f"{pre}.post_attention_layernorm.weight"] = torch.ones(
            g2.shape, dtype=out_dtype, device=device)

    g_final = store["model.norm.weight"]
    params["model.norm.weight"] = torch.ones(g_final.shape, dtype=out_dtype, device=device)
    params["lm_head.weight"] = rq(store["lm_head.weight"], g_final, "right", do_quant)
    return params


# ======================================================================
# 6) 数据: 把文本切成 seq_len 的 token 块
# ======================================================================

def load_token_blocks(tokenizer, seq_len, data_file=None, num_blocks=64, split="train"):
    if data_file and os.path.isfile(data_file):
        print(f"[data] 从本地文件读取: {data_file}")
        with open(data_file, "r", encoding="utf-8") as f:
            text = f.read()
    else:
        print("[data] 从 HuggingFace 加载 wikitext-2-raw-v1 ...")
        import datasets
        ds = datasets.load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1")
        text = "\n".join(ds[split]["text"])
    ids = tokenizer(text, return_tensors="pt").input_ids[0]
    n = (ids.numel() // seq_len) * seq_len
    ids = ids[:n].view(-1, seq_len)
    if ids.size(0) > num_blocks:
        idx = torch.randperm(ids.size(0))[:num_blocks]
        ids = ids[idx]
    print(f"[data] 共 {ids.size(0)} 个长度 {seq_len} 的 token 块")
    return ids


# ======================================================================
# 7) 主流程
# ======================================================================

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_path", type=str, required=True)
    ap.add_argument("--output_rotation_path", type=str, default="./spinquant_rotation")
    ap.add_argument("--data_file", type=str, default=None,
                    help="本地 wikitext 文本; 缺省则联网下载 wikitext-2-raw-v1")
    ap.add_argument("--seq_len", type=int, default=1024)
    ap.add_argument("--num_blocks", type=int, default=128, help="参与训练的 token 块数")
    ap.add_argument("--max_steps", type=int, default=100)
    ap.add_argument("--lr", type=float, default=1.5)
    ap.add_argument("--group_size", type=int, default=64)
    ap.add_argument("--r4_seed", type=int, default=0, help="R4 固定 Hadamard 种子, 须与 apply 脚本一致")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--self_test", action="store_true",
                    help="自检: 关闭伪量化跑 1 步, 梯度应约为 0 (旋转等价性验证)")
    ap.add_argument("--log_every", type=int, default=10)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device(args.device if (args.device != "cuda" or torch.cuda.is_available())
                          else "cpu")
    print(f"[env] device = {device}, cuda_available = {torch.cuda.is_available()}")

    import transformers
    print(f"[load] 加载模型 {args.model_path} (bf16, 先落 CPU) ...")
    model = transformers.AutoModelForCausalLM.from_pretrained(
        args.model_path, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True)
    tokenizer = transformers.AutoTokenizer.from_pretrained(args.model_path)
    model.eval()
    for p in model.parameters():
        p.requires_grad = False

    # 解绑 + R4 固定融合 (在 CPU 上完成, 与部署 apply 脚本公式一致)
    _untie_lm_head(model)
    apply_r4_fixed(model, seed=args.r4_seed)

    # 权重转存 CPU -> 模型壳移到 device -> 清空模块内大权重显存
    model.to(device)

    if args.self_test:
        # 等价性自检的正确判据: 对比 "原模型 loss" 与 "旋转后 loss"。
        # 注意不能用 "梯度≈0" 判据: bf16 舍入会破坏严格旋转不变性,
        # 梯度是噪声级 (约 0.1~1), 只有精确算术下才恒为 0。
        blocks = load_token_blocks(tokenizer, args.seq_len, args.data_file, 4).to(device)
        with torch.no_grad():
            out0 = model(blocks[:1], labels=blocks[:1], use_cache=False)
            loss_orig = out0.loss.item()
        print(f"[self_test] 原模型 loss = {loss_orig:.4f}")

    store = stash_weights_cpu(model)
    empty_module_params(model, store.keys(), device)

    hidden = model.config.hidden_size
    out_dtype = torch.bfloat16
    R1 = torch.nn.Parameter(
        random_hadamard_matrix(hidden, seed=args.seed).to(torch.float32).to(device))
    print(f"[init] R1 形状 {tuple(R1.shape)}, 随机 Hadamard 初始化")

    if args.self_test:
        print("[self_test] 关闭伪量化跑 1 步, 对比旋转前后 loss 验证等价性 ...")
        # 复用前面已加载的 blocks, 保证前后 loss 用同一批数据
        input_ids = blocks[:1]
        params = build_rotated_params(store, model.config, R1, args.group_size,
                                      do_quant=False, device=device, out_dtype=out_dtype)
        out = functional_call(model, params, (input_ids,),
                              kwargs={"labels": input_ids, "use_cache": False})
        loss_rot = out.loss.item()
        diff = abs(loss_rot - loss_orig)
        print(f"[self_test] 原 loss = {loss_orig:.4f}, 旋转后 loss = {loss_rot:.4f}, "
              f"|diff| = {diff:.4f}")
        # bf16 舍入噪声量级约 1e-2; 若融合公式错误 diff 会是 O(1)
        print("[self_test] " + ("PASS: 旋转前后 loss 一致, R1 融合公式正确" if diff < 0.05
                                else "FAIL: loss 差异过大, 请检查融合公式"))
        return

    blocks = load_token_blocks(tokenizer, args.seq_len, args.data_file,
                               args.num_blocks).to(device)

    optimizer = SGDG([R1], lr=args.lr, momentum=0, stiefel=True)

    # cosine 学习率 (与官方一致)
    def lr_at(step):
        return args.lr * 0.5 * (1 + math.cos(math.pi * step / max(1, args.max_steps)))

    print(f"[train] max_steps={args.max_steps}, seq_len={args.seq_len}, "
          f"group_size={args.group_size}, W4 伪量化开启")
    R1.requires_grad = True
    for step in range(args.max_steps):
        for pg in optimizer.param_groups:
            pg["lr"] = lr_at(step)
        input_ids = blocks[step % blocks.size(0)].unsqueeze(0)

        params = build_rotated_params(store, model.config, R1, args.group_size,
                                      do_quant=True, device=device, out_dtype=out_dtype)
        out = functional_call(model, params, (input_ids,),
                              kwargs={"labels": input_ids, "use_cache": False})
        loss = out.loss

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        del params  # 及时释放本步组装的权重

        if step % args.log_every == 0 or step == args.max_steps - 1:
            with torch.no_grad():
                orth_err = (R1 @ R1.t() - torch.eye(hidden, device=device)).abs().max().item()
            print(f"  step {step:4d} | loss {loss.item():.4f} | "
                  f"lr {lr_at(step):.4f} | orth_err {orth_err:.2e}", flush=True)

    # 保存
    os.makedirs(args.output_rotation_path, exist_ok=True)
    R1_cpu = R1.detach().cpu()
    torch.save({"R1": R1_cpu}, os.path.join(args.output_rotation_path, "R.pt"))
    try:
        import numpy as np
        np.save(os.path.join(args.output_rotation_path, "R1.npy"),
                R1_cpu.to(torch.float32).numpy())
    except Exception as e:
        print(f"[warn] 保存 npy 失败: {e}")
    print(f"\n[done] 旋转矩阵已保存: {args.output_rotation_path} (R.pt / R1.npy)")
    print("       下一步: python apply_spinquant_rotation.py --rotation <R.pt> ... 融合并导出")


if __name__ == "__main__":
    main()
