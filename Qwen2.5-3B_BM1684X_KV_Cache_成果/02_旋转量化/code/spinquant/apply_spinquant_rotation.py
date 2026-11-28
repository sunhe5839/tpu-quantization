# -*- coding: utf-8 -*-
"""
SpinQuant 复现脚本 —— 离线融合旋转矩阵 (learned R1 + fixed R4)
================================================================
论文: SpinQuant: LLM Quantization with Learned Rotations (ICLR 2025)

一、融合内容 (与 optimize_spinquant_rotation.py 的训练口径严格一致)
------------------------------------------------------------
  R1  残差流旋转 (hidden_size): 加载训练得到的矩阵 (R.pt / R1.npy),
      先把 RMSNorm gamma 吸收进线性层, 再对残差流施加正交旋转。
  R4  V 支路旋转 + o_proj 逆旋转 (head_dim): 固定随机 Hadamard,
      种子 (--r4_seed) 必须与训练脚本一致, 否则与训练时不一致。

  不融合 R2 (RoPE 后 Q/K, 需在线) 与 R3 (SwiGLU 后, 需在线)。

二、与 QuaRot 复现脚本的差异
------------------------------------------------------------
  apply_quarot_rotation.py 的 R1 是随机 Hadamard; 本脚本的 R1 是
  学习得到的矩阵。其余融合公式、解绑、bias 旋转、真校验逻辑完全一致,
  保证 SpinQuant vs QuaRot 的对照只来自 "R1 learned vs random"。

三、用法
------------------------------------------------------------
  python apply_spinquant_rotation.py \
      --model_path /workspace/Qwen2.5-3B-Instruct \
      --rotation /workspace/qwen_spinquant/rotation/R.pt \
      --output_dir /workspace/qwen_spinquant/model \
      --dtype float32 --verify

  若旋转矩阵是 npy: --rotation /path/R1.npy
"""

import argparse
import os
import copy

import torch


# ======================================================================
# 1) Sylvester Hadamard + 随机符号翻转 (R4 固定矩阵, 与训练脚本一致)
# ======================================================================

def sylvester_hadamard(n):
    """迭代构造 n x n Sylvester Hadamard (n 为 2 的幂)。"""
    H = torch.tensor([[1.0]])
    while H.shape[0] < n:
        H = torch.cat([torch.cat([H, H], dim=1), torch.cat([H, -H], dim=1)], dim=0)
    return H


def random_hadamard_matrix(dim, seed=0):
    """归一化随机化 Hadamard: R = diag(±1) @ H / sqrt(dim), 满足 R R^T = I。"""
    import math
    H = sylvester_hadamard(dim) / math.sqrt(dim)
    g = torch.Generator().manual_seed(seed)
    d = torch.randint(0, 2, (dim,), generator=g).float() * 2 - 1
    return torch.diag(d) @ H


def load_rotation(path, expected_dim):
    """加载学习得到的 R1, 支持 .pt (dict{'R1':...}) 与 .npy。"""
    if path.endswith(".npy"):
        import numpy as np
        R = torch.from_numpy(np.load(path)).float()
    else:
        obj = torch.load(path, map_location="cpu")
        R = obj["R1"] if isinstance(obj, dict) else obj
        R = R.float()
    assert R.shape == (expected_dim, expected_dim), \
        f"R1 形状 {tuple(R.shape)} 与 hidden_size {expected_dim} 不符"
    # 正交性检查 (训练后应接近单位阵)
    err = (R @ R.t() - torch.eye(expected_dim)).abs().max().item()
    print(f"[load] R1 来自 {path}, 正交性误差 max|R R^T - I| = {err:.3e}")
    if err > 1e-2:
        print("[warn] 正交性误差偏大, 请确认旋转矩阵文件正确")
    return R


# ======================================================================
# 2) R1: 吸收 RMSNorm + 全局旋转残差流 (与 QuaRot 脚本公式一致)
# ======================================================================

def _absorb_norm_into_linear(norm_weight, linear):
    """把 RMSNorm 的 gamma 按输入维吸收进 linear.weight, bias 不受影响。"""
    g = norm_weight.to(linear.weight.dtype)
    with torch.no_grad():
        linear.weight.copy_(linear.weight * g)


def _untie_lm_head(model):
    """若 embedding 与 lm_head 共享权重, 先解绑 (R1 对两者变换不同)。"""
    emb_w = model.model.embed_tokens.weight
    lm_w = model.lm_head.weight
    if emb_w.data_ptr() == lm_w.data_ptr():
        print("[R1] 检测到 embedding/lm_head 权重共享, 解绑 lm_head ...")
        model.lm_head.weight = torch.nn.Parameter(lm_w.clone())
        if hasattr(model.config, "tie_word_embeddings"):
            model.config.tie_word_embeddings = False


def apply_r1(model, H):
    """R1: 全局旋转残差流。H 为 hidden_size 维正交矩阵 (learned)。"""
    backbone = model.model
    H = H.to(next(model.parameters()).dtype)

    _untie_lm_head(model)

    with torch.no_grad():
        emb = backbone.embed_tokens
        emb.weight.copy_(emb.weight @ H)

        for layer in backbone.layers:
            attn, mlp = layer.self_attn, layer.mlp
            g1 = layer.input_layernorm.weight
            g2 = layer.post_attention_layernorm.weight

            for lin in (attn.q_proj, attn.k_proj, attn.v_proj):
                _absorb_norm_into_linear(g1, lin)
                lin.weight.copy_(lin.weight @ H)
            for lin in (mlp.gate_proj, mlp.up_proj):
                _absorb_norm_into_linear(g2, lin)
                lin.weight.copy_(lin.weight @ H)

            attn.o_proj.weight.copy_(H.t() @ attn.o_proj.weight)
            mlp.down_proj.weight.copy_(H.t() @ mlp.down_proj.weight)

            layer.input_layernorm.weight.data.fill_(1.0)
            layer.post_attention_layernorm.weight.data.fill_(1.0)

        g_final = backbone.norm.weight
        lm = model.lm_head
        _absorb_norm_into_linear(g_final, lm)
        lm.weight.copy_(lm.weight @ H)
        backbone.norm.weight.data.fill_(1.0)


# ======================================================================
# 3) R4: V 支路固定 Hadamard 旋转 (含 bias) + o_proj 逆旋转
# ======================================================================

def apply_r4(model, H_head):
    """R4: 对每个 block 的 v_proj/o_proj 融合 head_dim Hadamard (含 bias)。"""
    cfg = model.config
    head_dim = getattr(cfg, "head_dim", cfg.hidden_size // cfg.num_attention_heads)
    n_kv = cfg.num_key_value_heads
    n_q = cfg.num_attention_heads

    H_head = H_head.to(next(model.parameters()).dtype)
    R_v = torch.kron(torch.eye(n_kv, dtype=H_head.dtype), H_head)
    R_o = torch.kron(torch.eye(n_q, dtype=H_head.dtype), H_head)

    R_v32, R_o32 = R_v.float(), R_o.float()
    with torch.no_grad():
        for block in model.model.layers:
            v_proj, o_proj = block.self_attn.v_proj, block.self_attn.o_proj
            # CPU 上 bf16 matmul 会走慢速单线程路径, 统一用 fp32 计算再转回
            v_proj.weight.copy_((R_v32.t() @ v_proj.weight.float()).to(v_proj.weight.dtype))
            if v_proj.bias is not None:
                v_proj.bias.copy_((v_proj.bias.float() @ R_v32).to(v_proj.bias.dtype))
            o_proj.weight.copy_((o_proj.weight.float() @ R_o32).to(o_proj.weight.dtype))


# ======================================================================
# 4) 等价性校验 (旋转前备份, 真校验)
# ======================================================================

@torch.no_grad()
def verify_equivalence(model_orig, model_rot, tokenizer, seq_len=16, seed=0):
    torch.manual_seed(seed)
    ids = torch.randint(0, tokenizer.vocab_size, (1, seq_len))
    model_orig.eval()
    model_rot.eval()
    out_orig = model_orig(ids).logits
    out_rot = model_rot(ids).logits
    diff = (out_orig - out_rot).abs().max().item()
    rel = diff / (out_orig.abs().max().item() + 1e-9)
    print(f"[verify] 最大绝对差={diff:.6e}  相对差={rel:.6e}")
    ok = rel < 1e-4
    print("[verify] " + ("PASS: 旋转融合与原模型严格等价" if ok else "FAIL: 输出不一致"))
    return ok


# ======================================================================
# 5) 入口
# ======================================================================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--rotation", type=str, required=True,
                        help="学习得到的 R1 (R.pt 或 R1.npy)")
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--r4_seed", type=int, default=0,
                        help="R4 固定 Hadamard 种子, 须与训练脚本 --r4_seed 一致")
    parser.add_argument("--verify", action="store_true", help="导出前做端到端等价校验")
    parser.add_argument("--dtype", type=str, default="float32", help="float32 或 bfloat16")
    args = parser.parse_args()

    import transformers
    dtype = torch.float32 if args.dtype == "float32" else torch.bfloat16

    print(f"加载模型: {args.model_path} ...")
    model = transformers.AutoModelForCausalLM.from_pretrained(args.model_path, torch_dtype=dtype)
    tokenizer = transformers.AutoTokenizer.from_pretrained(args.model_path)
    cfg = model.config

    hidden = cfg.hidden_size
    head_dim = getattr(cfg, "head_dim", hidden // cfg.num_attention_heads)
    print(f"hidden={hidden}, head_dim={head_dim}, kv_heads={cfg.num_key_value_heads}")

    # 加载学习得到的 R1
    R1 = load_rotation(args.rotation, hidden)

    # 旋转前备份 (真校验的前提)
    print("校验前备份原始模型 ...")
    model_orig = copy.deepcopy(model)

    # R1: 残差流旋转 (learned)
    print(f"[R1] 残差流旋转 (learned): {list(R1.shape)}")
    apply_r1(model, R1)

    # R4: V 支路固定 Hadamard (种子与训练一致)
    H_head = random_hadamard_matrix(head_dim, seed=args.r4_seed)
    print(f"[R4] head_dim 固定 Hadamard 旋转 (seed={args.r4_seed}): {list(H_head.shape)}")
    apply_r4(model, H_head)

    if args.verify:
        print("开始等价性校验 ...")
        if not verify_equivalence(model_orig, model, tokenizer):
            raise SystemExit("校验未通过，终止保存以避免污染模型。")

    os.makedirs(args.output_dir, exist_ok=True)
    model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    print(f"\n完成！旋转融合模型已保存: {args.output_dir}")


if __name__ == "__main__":
    main()
