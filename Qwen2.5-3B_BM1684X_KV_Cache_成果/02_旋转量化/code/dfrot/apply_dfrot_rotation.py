# -*- coding: utf-8 -*-
"""
DFRot 旋转融合脚本 —— 将 Procrustes 学到的旋转矩阵融合进模型权重
================================================================
论文: DFRot: Achieving Outlier-Free and Massive Activation-Free
        for Rotated LLMs with Refined Rotation (COLM 2025)

核心思路：
  DFRot 通过正交 Procrustes 变换（SVD 闭式解）迭代优化旋转矩阵，
  最小化旋转后激活值的量化误差。学到的旋转矩阵 R 用于全局残差流旋转（R1），
  融合方式与 QuaRot 的 R1 完全一致：
    - 先吸收 RMSNorm 的 gamma 进线性层
    - 输入侧线性层右乘 R
    - 输出侧线性层左乘 R^T
    - embedding 右乘 R
    - lm_head 吸收 final gamma 后右乘 R

用法:
    python apply_dfrot_rotation.py \
        --model_path /workspace/Qwen2.5-3B-Instruct \
        --rotation_matrix /workspace/qwen_dfrot/rotation/Qwen2.5-3B-4.npy \
        --output_dir /workspace/qwen_dfrot/model \
        --verify
"""

import argparse
import os
import copy

import numpy as np
import torch


# ======================================================================
# 1) 吸收 RMSNorm + 全局旋转残差流（与 QuaRot R1 相同）
# ======================================================================

def _absorb_norm_into_linear(norm_weight, linear):
    """把 RMSNorm 的 gamma 按输入维吸收进 linear.weight, bias 不受影响。"""
    g = norm_weight.to(linear.weight.dtype)
    with torch.no_grad():
        linear.weight.copy_(linear.weight * g)  # [out,in] * [in] 按列缩放


def _untie_lm_head(model):
    """若 embedding 与 lm_head 共享权重 (tie_word_embeddings), 先解绑。"""
    emb_w = model.model.embed_tokens.weight
    lm_w = model.lm_head.weight
    if emb_w.data_ptr() == lm_w.data_ptr():
        print("[R1] 检测到 embedding/lm_head 权重共享, 解绑 lm_head ...")
        model.lm_head.weight = torch.nn.Parameter(lm_w.clone())
        if hasattr(model.config, "tie_word_embeddings"):
            model.config.tie_word_embeddings = False


def apply_learned_rotation(model, R):
    """将学到的旋转矩阵 R 融合进模型（全局残差流旋转）。

    R: [hidden_size, hidden_size] 正交矩阵（从 Procrustes 优化得到）
    """
    backbone = model.model
    R = R.to(next(model.parameters()).dtype)

    # 共享权重必须先解绑
    _untie_lm_head(model)

    with torch.no_grad():
        # embedding: E' = E @ R
        emb = backbone.embed_tokens
        emb.weight.copy_(emb.weight @ R)

        for layer in backbone.layers:
            attn, mlp = layer.self_attn, layer.mlp
            g1 = layer.input_layernorm.weight            # 喂给 q/k/v
            g2 = layer.post_attention_layernorm.weight   # 喂给 gate/up

            # 输入侧: 吸收 gamma 后右乘 R
            for lin in (attn.q_proj, attn.k_proj, attn.v_proj):
                _absorb_norm_into_linear(g1, lin)
                lin.weight.copy_(lin.weight @ R)
            for lin in (mlp.gate_proj, mlp.up_proj):
                _absorb_norm_into_linear(g2, lin)
                lin.weight.copy_(lin.weight @ R)

            # 输出侧: 左乘 R^T
            attn.o_proj.weight.copy_(R.t() @ attn.o_proj.weight)
            mlp.down_proj.weight.copy_(R.t() @ mlp.down_proj.weight)

            # RMSNorm 置为纯归一化
            layer.input_layernorm.weight.data.fill_(1.0)
            layer.post_attention_layernorm.weight.data.fill_(1.0)

        # final norm -> lm_head
        g_final = backbone.norm.weight
        lm = model.lm_head
        _absorb_norm_into_linear(g_final, lm)
        lm.weight.copy_(lm.weight @ R)
        backbone.norm.weight.data.fill_(1.0)


# ======================================================================
# 2) 等价性校验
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
# 3) 入口
# ======================================================================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--rotation_matrix", type=str, required=True,
                        help="Procrustes 优化得到的旋转矩阵 (.npy 文件)")
    parser.add_argument("--output_dir", type=str, required=True)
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
    print(f"hidden={hidden}")

    # 加载学到的旋转矩阵
    print(f"加载旋转矩阵: {args.rotation_matrix}")
    R = torch.from_numpy(np.load(args.rotation_matrix)).to(torch.float32)
    print(f"旋转矩阵形状: {list(R.shape)}")
    assert R.shape == (hidden, hidden), f"旋转矩阵维度 {R.shape} 与 hidden_size {hidden} 不匹配"

    # 验证正交性
    orth_err = (R @ R.t() - torch.eye(hidden)).abs().max().item()
    print(f"正交性误差: {orth_err:.6e}")
    if orth_err > 1e-3:
        print("[警告] 旋转矩阵正交性较差，可能影响等价性")

    # 旋转前备份
    print("校验前备份原始模型 ...")
    model_orig = copy.deepcopy(model)

    # 融合旋转
    print("融合学到的旋转矩阵 ...")
    apply_learned_rotation(model, R)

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
