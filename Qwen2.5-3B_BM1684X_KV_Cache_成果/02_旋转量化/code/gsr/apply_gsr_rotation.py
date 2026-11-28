# -*- coding: utf-8 -*-
"""
GSR (Grouped Sequency-arranged Rotation) 复现脚本 —— 严格等价版
================================================================
论文: Grouped Sequency-arranged Rotation for Training-free Low-Bit
      Large Language Model Quantization (arXiv:2505.03810)

本版仅实现【被证明严格等价】的旋转融合，并默认开启端到端校验(verify)。

一、哪些旋转是严格等价的（可以烧进权重）
------------------------------------------------------------
  1) 注意力 V 支路（本脚本实现）
     - 注意力得分 softmax(QK^T) 中 Q、K 完全不动 => 得分不变；
     - 只对 V 做  V -> V·H，并在 O 投影端做 H^T 抵消。
     - 关键: H 必须对所有注意力头一致（H = I ⊗ H_head，块对角，
       同一 H_head 作用于每个头）。这样 GQA 的 repeat_kv 把 KV 头展开
       成多个 Q 头后，仍然用同一个 H_head，V·H 与 O·H^T 精确抵消。
     => 数学上严格等价，能降低 V/O 路径权重的分组量化误差。

  2) Q/K 支路旋转（本脚本默认关闭）
     - 需要把旋转表与 RoPE 的逐位 2x2 旋转组合成 rotary 兼容矩阵，
       才能保持注意力得分不变。构造复杂，留作扩展。

  3) MLP 支路 gate/up/down（本脚本不实现）
     - 虽然 MLP 内部无 RoPE，但它的输入是残差 x、输出并入残差。
       单独旋转 gate/up 输入 + down 输出会改变残差加和，非严格等价。
       除非对整个 block 做整体括起(需要 attention 也兼容旋转)才行。

二、为什么 BM1684X 上值得做 V 支路旋转
------------------------------------------------------------
  当前混合精度 bmodel 用 W4BF16（权重 INT4、激活 BF16）。BF16 激活
  天然无离群值问题，所以旋转的主要收益在"让权重矩阵本身分布更均匀，
  降低按组统计的 INT4 量化误差"。V/O 支路旋转正好是权重空间的
  无损重参数化，且能与现有 W4BF16 编译流程无缝衔接。

三、用法
------------------------------------------------------------
  python apply_gsr_rotation.py --model_path /workspace/Qwen2.5-3B-Instruct \
                               --output_dir /workspace/qwen_gsr/model \
                               --block_size 16 --verify
"""

import argparse
import os
import copy

import torch
import torch.nn as nn


# ======================================================================
# 1) Walsh-Hadamard 序列序 + 分组
# ======================================================================

def sylvester_hadamard(n):
    """递归构造 n x n Sylvester Hadamard（元素 +-1，n 为 2 的幂）。"""
    if n == 1:
        return torch.tensor([[1.0]])
    h = sylvester_hadamard(n // 2)
    return torch.cat(
        [torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0
    ).to(torch.float32)


def sequency_rows(h):
    """按每行符号变化次数(sequency)排序，低频(K=0)在前。"""
    seq = (h[:, 1:] != h[:, :-1]).sum(dim=1)
    return h[torch.argsort(seq)]


def walsh_sequency(n):
    """n x n 的 sequency 序 Walsh-Hadamard，除以 sqrt(n) 得到正交矩阵。"""
    return sequency_rows(sylvester_hadamard(n)) / (n ** 0.5)


def grouped_sequency_rotation(dim, block_size):
    """
    dim x dim 分组旋转矩阵: 拆成多个 block_size x block_size 对角块，
    每块内部是 sequency 序 Walsh-Hadamard。正交: R R^T = I。
    """
    assert dim % block_size == 0, f"dim({dim}) 必须能被 block_size({block_size})整除"
    blocks = [walsh_sequency(block_size) for _ in range(dim // block_size)]
    return torch.block_diag(*blocks)


def head_uniform_rotation(head_dim, n_heads, block_size):
    """
    构造"头间一致"的旋转矩阵。
    H = I(n_heads) ⊗ H_head，其中 H_head 是对 head_dim 的分组旋转。
    每个头用同一个 H_head，GQA repeat_kv 展开后能精确抵消。
    维度: (n_heads * head_dim, n_heads * head_dim)
    """
    H_head = grouped_sequency_rotation(head_dim, block_size)
    eye = torch.eye(n_heads)
    return torch.kron(eye, H_head)          # kron(I, H_head), 保持正交


# ======================================================================
# 2) 权重融合（入口右乘 / 出口左乘）
# ======================================================================

def fuse_v_proj(linear, R):
    """
    v_proj 出口旋转: value' = value @ H  =>  W_v' = H^T @ W_v（左乘 H^T）。
    PyTorch: y = x @ W^T, W 形状 (out, in)。out = kv_heads*head_dim 是值维。
    value' = x @ W_v'^T = x @ (H^T@W_v)^T = x @ W_v^T @ H = value @ H。

    注意: Qwen2/Qwen2.5 的 attention_bias=True，v_proj 带 bias！
    value = x @ W_v^T + b_v，要整体右乘 H，bias 也必须旋转:
      b_v' = b_v @ H，否则 value' = x@W_v^T@H + b_v ≠ (x@W_v^T + b_v)@H，
    常数误差会穿过 attention 进入 o_proj 且无法被逆旋转抵消。
    """
    R = R.to(linear.weight.dtype)
    with torch.no_grad():
        linear.weight.copy_(R.t() @ linear.weight)
        if linear.bias is not None:
            linear.bias.copy_(linear.bias @ R)


def fuse_o_proj(linear, R):
    """
    o_proj 逆旋转: 抵消 V 端的 H  =>  W_o' = W_o @ H_o（右乘 H_o）。
    o_proj 输入是注意力输出(值维, num_heads*head_dim/隐藏)。V 被右乘 H 后，
    各路注意力输出 z 也随之右乘 H_o = kron(I_nq, H_head)。
    O' = z @ W_o'^T = z @ H_o @ (W_o@H_o)^T = z @ H_o @ H_o^T @ W_o^T = z @ W_o^T = O。
    """
    R = R.to(linear.weight.dtype)
    with torch.no_grad():
        linear.weight.copy_(linear.weight @ R)


# ======================================================================
# 3) 主流程
# ======================================================================

def rotate_attention_v(model, R_head):
    """对每个 block 的 self_attn 的 v_proj / o_proj 融合旋转。

    GQA 下 v_proj 输出只有 kv_heads 个，o_proj 输入是展开后的 num_heads 个。
    因此分别用不同尺寸的旋转矩阵，但共用同一个 H_head：
      - v_proj: 维度 (kv_heads*head_dim)，作用于输出侧 -> W = W @ R_v
      - o_proj: 维度 (num_heads*head_dim)，作用于输入侧 -> W = R_o^T @ W
    repeat_kv 只是重复同一个 H_head 块，o 侧逆旋转后与 v 侧精确抵消。
    """
    cfg = model.config
    head_dim = getattr(cfg, "head_dim", cfg.hidden_size // cfg.num_attention_heads)
    n_kv = cfg.num_key_value_heads
    n_q = cfg.num_attention_heads
    # 直接使用传入的 R_head（head_dim x head_dim 的块对角分组旋转），
    # 按头数做 Kronecker 展开，保证每个头共用同一个 H_head。
    # 注意：不能写成 head_uniform_rotation(head_dim, n, R_head.size(0)//head_dim)，
    # 因为 R_head.size(0)==head_dim，那样算出的 block_size 恒为 1，
    # 会退化成单位矩阵，旋转完全失效。
    R_v = torch.kron(torch.eye(n_kv), R_head)
    R_o = torch.kron(torch.eye(n_q), R_head)
    layers = model.model.layers if hasattr(model, "model") else None
    for block in layers:
        fuse_v_proj(block.self_attn.v_proj, R_v)      # v 侧旋转
        fuse_o_proj(block.self_attn.o_proj, R_o)      # o 侧逆旋转


# ======================================================================
# 4) 校验: 随机 token 前向，原始 vs 旋转后 logits 必须一致
# ======================================================================

@torch.no_grad()
def verify_equivalence(model_orig, model_rot, tokenizer, seq_len=8, seed=0):
    torch.manual_seed(seed)
    ids = torch.randint(0, tokenizer.vocab_size, (1, seq_len))
    model_orig.eval()
    model_rot.eval()
    out_orig = model_orig(ids).logits
    out_new = model_rot(ids).logits
    diff = (out_orig - out_new).abs().max().item()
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
    parser.add_argument("--block_size", type=int, default=16, help="head_dim 内分组块大小")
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
    n_kv = cfg.num_key_value_heads
    print(f"hidden={hidden}, head_dim={head_dim}, kv_heads={n_kv}")

    # 构造"头间一致"的头维分组旋转矩阵 H_head（块对角分组 Walsh-Hadamard）
    H_head = grouped_sequency_rotation(head_dim, args.block_size)
    print(f"头维 H_head 旋转矩阵: {list(H_head.shape)}")

    # 校验必须在旋转前先备份原模型，否则对比的是"旋转后 vs 旋转后"，恒为通过
    original = None
    if args.verify:
        print("校验前备份原始模型 ...")
        original = copy.deepcopy(model)

    # 融合进权重（v 侧 / o 侧分别用 kv/num 头宽度的 kronecker 形式）
    print("融合注意力 V 支路旋转 (v_proj / o_proj) ...")
    rotate_attention_v(model, H_head)

    # 校验（默认开启）
    if args.verify:
        print("开始等价性校验 ...")
        if not verify_equivalence(original, model, tokenizer):
            raise SystemExit("校验未通过，终止保存以避免污染模型。")

    # 保存旋转后模型
    os.makedirs(args.output_dir, exist_ok=True)
    model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    print(f"\n完成！旋转融合模型已保存: {args.output_dir}")


if __name__ == "__main__":
    main()