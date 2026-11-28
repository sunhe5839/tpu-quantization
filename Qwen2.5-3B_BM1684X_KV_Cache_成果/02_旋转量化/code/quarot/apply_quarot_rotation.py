# -*- coding: utf-8 -*-
"""
QuaRot 复现脚本 —— 离线可融合子集 (R1 全局残差旋转 + R4 V 支路旋转)
================================================================
论文: QuaRot: Outlier-Free 4-Bit Inference in Rotated LLMs (NeurIPS 2024)

一、论文四个旋转与本报价实现的取舍
------------------------------------------------------------
  R1  全局旋转残差流 (embedding / 每 block 输入 / lm_head 输入)
      -> 可离线融合。前提: 先把 RMSNorm 的仿射权重 gamma 吸收进
         其后的线性层, 令 RMSNorm 变为"纯归一化"(weight=1)。
         纯 RMSNorm 对正交旋转协变: RMSNorm(x@H) = RMSNorm(x)@H,
         因为 ||x@H|| = ||x|| (H 正交), rms 不变。
  R2  head_dim 旋转 Q/K (RoPE 之后)   -> 需在线, 本离线流水线不做。
  R3  down_proj 输入旋转 (SwiGLU 之后) -> 需在线, 本离线流水线不做。
  R4  V 支路旋转 + o_proj 逆旋转       -> 可离线融合 (含 v_proj bias)。

  本脚本实现 R1 + R4, 是离线编译流水线下对论文的忠实最大子集。
  用 --no-r1 可退化为"仅 R4 (V 支路全局 Hadamard)", 用于与 GSR
  (V 支路分组 sequency 序) 做同口径对照。

二、R1 的数学 (为什么必须先吸收 RMSNorm)
------------------------------------------------------------
  原始: y = RMSNorm(x) @ W^T = (x * gamma / rms(x)) @ W^T
                              = (x / rms(x)) @ (W * gamma)^T
  即把 gamma 按输入维吸收进 W (W_abs = W * gamma), 并令 norm.weight=1。
  之后对残差流施加正交旋转 x' = x @ H:
      输入侧线性层 (q/k/v/gate/up):  W' = W_abs @ H      (右乘 H)
      输出侧线性层 (o/down):         W' = H^T @ W        (左乘 H^T)
      embedding:                     E' = E @ H
      lm_head:                       W' = (W * gamma_final) @ H
  如此整个残差流处于旋转域, 激活离群值被 Hadamard 打散, 利于 W4 量化。

  注意: 若 embedding 与 lm_head 共享权重 (tie_word_embeddings,
  Qwen2.5-3B-Instruct 即共享), 两者需要不同的变换 (E@H vs (E*g)@H),
  同一张量无法同时满足, 必须先解绑 (克隆独立 lm_head) 再旋转。

三、R4 的数学 (V 支路, 含 bias)
------------------------------------------------------------
  v_proj 出口旋转:  value' = value @ H_v
      W_v' = H_v^T @ W_v          (左乘 H_v^T)
      b_v' = b_v @ H_v            (bias 也必须旋转! Qwen2.5 attention_bias=True)
  o_proj 逆旋转 (抵消 V 端 H_v, 同时保持 R1 的旋转输出):
      W_o' = W_o @ H_v_o          (右乘, H_v_o 按 q 头数构造)

四、用法
------------------------------------------------------------
  # 完整 QuaRot (R1 + R4):
  python apply_quarot_rotation.py --model_path /workspace/Qwen2.5-3B-Instruct \
                                  --output_dir /workspace/qwen_quarot/model --verify
  # 仅 R4 (与 GSR 同口径对照):
  python apply_quarot_rotation.py ... --verify --no-r1
"""

import argparse
import os
import copy

import torch


# ======================================================================
# 1) Sylvester Hadamard 矩阵 (正交, 元素 +-1, 维度须为 2 的幂)
# ======================================================================

def sylvester_hadamard(n):
    """迭代构造 n x n Sylvester Hadamard (n 为 2 的幂)。"""
    H = torch.tensor([[1.0]])
    while H.shape[0] < n:
        H = torch.cat(
            [torch.cat([H, H], dim=1), torch.cat([H, -H], dim=1)], dim=0
        )
    return H.to(torch.float32)


def hadamard_rotation(dim, seed=0):
    """dim x dim 随机化 Hadamard 旋转矩阵 (QuaRot 论文做法), 满足 R @ R^T = I。

    论文用"随机对角符号阵 D (Rademacher, ±1)"左乘 Hadamard:
        R = D @ H / sqrt(dim)
    D 的随机性打破 Hadamard 的固定结构, 使离群值打散更充分。
    正交性保持: (D H)(D H)^T = D H H^T D^T = D I D = I。
    seed 固定保证可复现。
    """
    H = sylvester_hadamard(dim) / (dim ** 0.5)
    g = torch.Generator().manual_seed(seed)
    d = torch.randint(0, 2, (dim,), generator=g).float() * 2 - 1  # ±1
    return torch.diag(d) @ H


# ======================================================================
# 2) R1: 吸收 RMSNorm + 全局旋转残差流
# ======================================================================

def _absorb_norm_into_linear(norm_weight, linear):
    """把 RMSNorm 的 gamma 按输入维吸收进 linear.weight, bias 不受影响。"""
    g = norm_weight.to(linear.weight.dtype)
    with torch.no_grad():
        linear.weight.copy_(linear.weight * g)  # [out,in] * [in] 按列缩放


def _untie_lm_head(model):
    """若 embedding 与 lm_head 共享权重 (tie_word_embeddings), 先解绑。

    R1 对两者需要不同的变换:
      embedding: E' = E @ H
      lm_head:   W' = (E * gamma_final) @ H
    共享同一张量时无法分别施加, 必须克隆出独立的 lm_head 权重。
    (TPU 流水线中 embedding 与 lm_head 本就编译为两个独立 bmodel,
     解绑不增加部署成本。)
    """
    emb_w = model.model.embed_tokens.weight
    lm_w = model.lm_head.weight
    if emb_w.data_ptr() == lm_w.data_ptr():
        print("[R1] 检测到 embedding/lm_head 权重共享, 解绑 lm_head ...")
        model.lm_head.weight = torch.nn.Parameter(lm_w.clone())
        if hasattr(model.config, "tie_word_embeddings"):
            model.config.tie_word_embeddings = False


def apply_r1(model, H):
    """R1: 全局旋转残差流。H 为 hidden_size 维归一化 Hadamard。"""
    backbone = model.model
    H = H.to(next(model.parameters()).dtype)

    # 共享权重必须先解绑, 否则 embedding 旋转会污染 lm_head
    _untie_lm_head(model)

    with torch.no_grad():
        # embedding: E' = E @ H
        emb = backbone.embed_tokens
        emb.weight.copy_(emb.weight @ H)

        for layer in backbone.layers:
            attn, mlp = layer.self_attn, layer.mlp
            g1 = layer.input_layernorm.weight            # 喂给 q/k/v
            g2 = layer.post_attention_layernorm.weight   # 喂给 gate/up

            # 输入侧: 吸收 gamma 后右乘 H
            for lin in (attn.q_proj, attn.k_proj, attn.v_proj):
                _absorb_norm_into_linear(g1, lin)
                lin.weight.copy_(lin.weight @ H)
            for lin in (mlp.gate_proj, mlp.up_proj):
                _absorb_norm_into_linear(g2, lin)
                lin.weight.copy_(lin.weight @ H)

            # 输出侧: 左乘 H^T (产生旋转域输出, 维持残差相加一致)
            attn.o_proj.weight.copy_(H.t() @ attn.o_proj.weight)
            mlp.down_proj.weight.copy_(H.t() @ mlp.down_proj.weight)

            # RMSNorm 置为纯归一化
            layer.input_layernorm.weight.data.fill_(1.0)
            layer.post_attention_layernorm.weight.data.fill_(1.0)

        # final norm -> lm_head
        g_final = backbone.norm.weight
        lm = model.lm_head
        _absorb_norm_into_linear(g_final, lm)
        lm.weight.copy_(lm.weight @ H)
        backbone.norm.weight.data.fill_(1.0)


# ======================================================================
# 3) R4: V 支路旋转 (权重 + bias) + o_proj 逆旋转
# ======================================================================

def apply_r4(model, H_head):
    """R4: 对每个 block 的 v_proj/o_proj 融合 head_dim 全局 Hadamard。

    GQA 下 v_proj 输出 kv_heads 个头, o_proj 输入 num_heads 个头,
    分别用不同宽度的 kron 矩阵, 但共用同一个 H_head, 保证 repeat_kv
    后精确抵消。v_proj 的 bias 一并旋转 (Qwen2.5 attention_bias=True)。
    """
    cfg = model.config
    head_dim = getattr(cfg, "head_dim", cfg.hidden_size // cfg.num_attention_heads)
    n_kv = cfg.num_key_value_heads
    n_q = cfg.num_attention_heads

    H_head = H_head.to(next(model.parameters()).dtype)
    R_v = torch.kron(torch.eye(n_kv), H_head)  # [n_kv*head_dim, ...]
    R_o = torch.kron(torch.eye(n_q), H_head)   # [n_q*head_dim, ...]

    layers = model.model.layers
    with torch.no_grad():
        for block in layers:
            v_proj, o_proj = block.self_attn.v_proj, block.self_attn.o_proj
            # v_proj: W' = R_v^T @ W ; b' = b @ R_v
            v_proj.weight.copy_(R_v.t() @ v_proj.weight)
            if v_proj.bias is not None:
                v_proj.bias.copy_(v_proj.bias @ R_v)
            # o_proj: W' = W @ R_o
            o_proj.weight.copy_(o_proj.weight @ R_o)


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
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--verify", action="store_true", help="导出前做端到端等价校验")
    parser.add_argument("--no-r1", action="store_true",
                        help="跳过 R1 全局残差旋转, 仅做 R4 (V 支路), 用于与 GSR 同口径对照")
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
    n_kv = cfg.num_key_value_heads
    print(f"hidden={hidden}, head_dim={head_dim}, kv_heads={n_kv}")

    # 旋转前备份 (真校验的前提)
    print("校验前备份原始模型 ...")
    model_orig = copy.deepcopy(model)

    # R1: 全局残差旋转
    if not args.no_r1:
        H_hidden = hadamard_rotation(hidden)
        print(f"[R1] 全局残差旋转矩阵: {list(H_hidden.shape)}")
        apply_r1(model, H_hidden)
    else:
        print("[R1] 已跳过 (--no-r1)")

    # R4: V 支路旋转
    H_head = hadamard_rotation(head_dim)
    print(f"[R4] head_dim 旋转矩阵: {list(H_head.shape)}")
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
