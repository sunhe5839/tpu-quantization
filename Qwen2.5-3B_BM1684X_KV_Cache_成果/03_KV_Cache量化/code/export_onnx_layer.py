#!/usr/bin/env python3
# ==============================================================================
#
# Copyright (C) 2025 Sophgo Technologies Inc.  All rights reserved.
#
# TPU-MLIR is licensed under the 2-Clause BSD License except for the
# third-party components.
#
# ==============================================================================
#
# Updated for transformers 5.x where:
# - rotary_emb moved from Qwen2Attention to Qwen2Model
# - Qwen2DecoderLayer.forward returns only hidden_states (no past_kv)
# - KV cache format changed to DynamicCache (uses [batch, kv_heads, seq, head_dim])
#
# This version uses manual attention computation with explicit tensor-based KV cache
# to ensure torch.onnx.export can trace the graph properly.
# ==============================================================================

import os
import math
import torch
import torch.nn as nn
import argparse
from tqdm import tqdm
from transformers import AutoModelForCausalLM

torch.set_grad_enabled(False)

parser = argparse.ArgumentParser(description='export onnx')
parser.add_argument('-m', '--model_path', type=str, help='path to the torch model')
parser.add_argument('-o', '--output', type=str, default="./tmp/onnx", help='output directory for onnx files')
parser.add_argument('-s', '--seq_length', type=int, default=512, help="sequence length")
parser.add_argument('-d', '--device', type=str, choices=["cpu", "cuda"], default="cpu")
parser.add_argument('--lmhead_with_topk', type=int, default=0, help="only trace the LmHeadWithTopK")
parser.add_argument('--kv_quant_mode', type=str, choices=['none', 'k4_pc', 'k8_pc'], default='none',
                    help="KV cache 量化模式: none=不量化(原样); k4_pc=per-channel 对称4bit K 量化+在线R3哈达玛旋转(伪量化,缓存不省显存); k8_pc=per-channel 对称8bit K/V 量化缓存(缓存INT8+per-channel scale,读取时GDMA动态反量化回F16,读取时GDMA动态反量化回F16,省显存2倍)")
parser.add_argument('--layer_idx', type=int, required=True, help='layer index to export (single-layer block/cache ONNX)')

args = parser.parse_args()

# 全局 KV 量化模式开关（默认 none 保持原流水线行为不变）
KV_QUANT_MODE = args.kv_quant_mode
LAYER_IDX = args.layer_idx

model_path = args.model_path
folder = args.output

device = torch.device(args.device)
if args.device == "cpu":
    dtype = torch.float
else:
    os.environ['CUDA_VISIBLE_DEVICES'] = "0"
    dtype = torch.bfloat16

origin_model = AutoModelForCausalLM.from_pretrained(
    model_path,
    trust_remote_code=True,
    torch_dtype=dtype,
    device_map="auto",
    attn_implementation="eager").eval()

for param in origin_model.parameters():
    param.requires_grad = False

config = origin_model.config
transformer = origin_model.model
layers = transformer.layers

SEQ_LENGTH = args.seq_length
NUM_LAYERS = config.num_hidden_layers
HIDDEN_SIZE = config.hidden_size
NUM_ATTENTION_HEADS = config.num_attention_heads
NUM_KEY_VALUE_HEADS = config.num_key_value_heads
HEAD_DIM = HIDDEN_SIZE // NUM_ATTENTION_HEADS
VOCAB_SIZE = config.vocab_size

print(f'\
Layers: {NUM_LAYERS}\n\
Hidden size: {HIDDEN_SIZE}\n\
Head dim: {HEAD_DIM}\n\
Q Heads: {NUM_ATTENTION_HEADS}\n\
KV Heads: {NUM_KEY_VALUE_HEADS}\n\
Seq length: {SEQ_LENGTH}\n')


def repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    """Repeat key/value heads for Grouped Query Attention."""
    if n_rep == 1:
        return x
    torch.manual_seed(0)  # for deterministic behavior - not actually needed
    # Use expand + reshape instead of repeat_interleave for traceability
    B, KV, S, D = x.shape
    x = x[:, :, None, :, :].expand(B, KV, n_rep, S, D)
    return x.reshape(B, KV * n_rep, S, D)


def fwht(x: torch.Tensor) -> torch.Tensor:
    """
    快速沃尔什-哈达玛变换（蝴蝶式，纯加减运算，ONNX 可追踪）。
    与 4090 实验 fht_interface_fallback.py 的 _fwht 完全一致:
      输入 x: [..., D]（D 为 2 的幂），输出等价于 x @ H.T，其中 H 为 ±1 哈达玛矩阵。
    用于在线 R3 旋转: 量化前把 Q/K 变换到哈达玛基，平滑离群值。
    注意: 该变换是未归一化的（范数放大 sqrt(D)），调用处需除以 sqrt(D)。
    """
    orig_shape = x.shape
    d = orig_shape[-1]
    y = x.reshape(-1, d)
    h = 1
    while h < d:
        y = y.view(-1, 2 * h)
        a, b = y[..., :h], y[..., h:]
        y = torch.cat([a + b, a - b], dim=-1)
        h *= 2
    return y.reshape(orig_shape)


def quantize_k_per_channel(k: torch.Tensor) -> torch.Tensor:
    """
    per-channel 对称 4bit K 量化 + 反量化。
    与 4090 实验 eval_rotation_utils.py 的 k_groupsize==-2 分支语义完全一致
    （k_sym=True: k_asym 未传默认 False; clip_ratio=1.0; bits=4）:
      - k: [B, H, S, D]，通道为最后一维
      - 统计跨 (B, H, S) 全部 token: 先与 0 裁剪(min(0,min), max(0,max)),
        对称化 xmax=max(|xmin|, xmax)，scale = xmax / 7（4bit 对称 maxq=7）
      - 全零通道 scale 置 1（避免除零）
      - q = clamp(round(k/scale), -8, 7); k_hat = scale * q
    """
    maxq = 7  # 2^(4-1) - 1, 对称量化的 maxq
    minq = -8  # -maxq - 1
    B, H, S, D = k.shape
    kt = k.reshape(-1, D).t()  # [D, B*H*S]，通道放行、token 展平
    zeros = torch.zeros(kt.shape[0])
    xmin = torch.minimum(kt.amin(dim=1), zeros)  # 与 0 裁剪（负向）
    xmax = torch.maximum(kt.amax(dim=1), zeros)  # 与 0 裁剪（正向）
    xmax_sym = torch.maximum(torch.abs(xmin), xmax)  # 对称量化取每通道最大绝对值
    scale = xmax_sym / maxq
    scale = torch.where(xmax_sym == 0, torch.ones_like(scale), scale)  # 全零通道防除零
    q = torch.clamp(torch.round(kt / scale.unsqueeze(1)), minq, maxq)
    k_hat = (scale.unsqueeze(1) * q).t().reshape(k.shape)
    return k_hat


def quantize_k8(x: torch.Tensor):
    """
    per-channel 对称 8bit 量化（prefill 用，自算 scale）。
    与 quantize_k_per_channel 同构，仅位宽不同:
      - x: [B, H, S, D]，通道为最后一维，跨 (B, H, S) 全部 token 统计
      - scale [D] = max(|xmin裁剪0|, |xmax裁剪0|) / 127，全零通道 scale 置 1
      - q = clamp(round(x/scale), -128, 127)，输出 INT8 张量（cache 以 INT8 存放）与 scale
    """
    maxq = 127.0  # 2^(8-1) - 1
    minq = -128
    B, H, S, D = x.shape
    xt = x.reshape(-1, D).t()  # [D, B*H*S]，通道放行、token 展平
    zeros = torch.zeros(xt.shape[0])
    xmin = torch.minimum(xt.amin(dim=1), zeros)  # 与 0 裁剪（负向）
    xmax = torch.maximum(xt.amax(dim=1), zeros)  # 与 0 裁剪（正向）
    xmax_sym = torch.maximum(torch.abs(xmin), xmax)  # 对称量化取每通道最大绝对值
    scale = xmax_sym / maxq
    scale = torch.where(xmax_sym == 0, torch.ones_like(scale), scale)  # 全零通道防除零
    q = torch.clamp(torch.round(xt / scale.unsqueeze(1)), minq, maxq)
    q = q.t().reshape(x.shape)  # [B, H, S, D] float
    return q.to(torch.int8), scale


def quantize_k8_s(x: torch.Tensor, scale: torch.Tensor):
    """
    用给定 scale 做 per-channel 对称 8bit 量化（decode 步用，复用 prefill 确定的 scale）。
    scale 在整个生成过程中固定，保证 cache 的历史 K/V 与反量化一致。
    """
    minq = -128
    maxq = 127
    B, H, S, D = x.shape
    xt = x.reshape(-1, D).t()
    q = torch.clamp(torch.round(xt / scale.unsqueeze(1)), minq, maxq)
    q = q.t().reshape(x.shape)
    return q.to(torch.int8)


def dequantize_k8(q_i8: torch.Tensor, scale: torch.Tensor):
    """INT8 -> float 反量化: k_hat = q * scale（scale 形状 [D]，广播到 [B,H,S,D]）。"""
    q_f = q_i8.to(torch.float32)
    B, H, S, D = q_f.shape
    return q_f * scale.reshape(1, 1, 1, D)


class CustomAttention(nn.Module):
    """
    Manual Qwen2 attention that explicitly computes Q/K/V, rotary, and KV cache updates.
    Uses only tensor operations so it's fully traceable by torch.onnx.export.

    For prefill (use_cache=False):
        Returns attn_output (no cache)

    For decode (use_cache=True, past_k/past_v provided):
        past_k, past_v: [batch, past_seq, kv_heads, head_dim]
        Returns: attn_output, new_k, new_v (new_k/new_v shape: [batch, past_seq+1, kv_heads, head_dim])
    """

    def __init__(self, attn_module, layer_idx):
        super().__init__()
        self.q_proj = attn_module.q_proj
        self.k_proj = attn_module.k_proj
        self.v_proj = attn_module.v_proj
        self.o_proj = attn_module.o_proj
        # transformers 5.x 移除了这些属性，直接用全局 config 值
        self.num_attention_heads = NUM_ATTENTION_HEADS
        self.num_key_value_heads = NUM_KEY_VALUE_HEADS
        self.head_dim = HEAD_DIM
        self.scaling = HEAD_DIM ** -0.5
        self.layer_idx = layer_idx

    def forward(self, hidden_states, attention_mask, position_ids,
                cos, sin, past_k=None, past_v=None, scale_k=None, scale_v=None):
        """
        hidden_states: [batch, seq, hidden_size]
        past_k, past_v: [batch, past_seq, kv_heads, head_dim] or None
        scale_k, scale_v: [head_dim] per-channel scale（k8_pc decode 步使用）or None
        cos, sin: [batch, seq, head_dim] (from rotary_emb)
        Returns:
            - During prefill (past_k is None): (attn_output, new_k, new_v[, out_scale_k, out_scale_v])
            - During decode: (attn_output, new_k, new_v[, None, None])
            k8_pc 模式额外返回 scale（prefill 时非 None，decode 时 None）
        """
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)

        # QKV projections
        query_states = self.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        key_states = self.k_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        # query_states: [batch, attn_heads, seq, head_dim]
        # key_states: [batch, kv_heads, seq, head_dim]
        # value_states: [batch, kv_heads, seq, head_dim]

        # Apply rotary embeddings via per-position Gather (与 decode 一致, 保证两张图权重张量一致)
        # cos, sin: [batch, full_seq, head_dim] 完整表; 按 position_ids 逐位 gather
        pos = position_ids.unsqueeze(-1).expand(-1, -1, self.head_dim)  # [batch, seq, head_dim]
        cos_g = torch.gather(cos, 1, pos)
        sin_g = torch.gather(sin, 1, pos)
        cos_t = cos_g.unsqueeze(1)  # [batch, 1, seq, head_dim]
        sin_t = sin_g.unsqueeze(1)
        query_states = query_states * cos_t + self._rotate_half(query_states) * sin_t
        key_states = key_states * cos_t + self._rotate_half(key_states) * sin_t

        # 量化分支
        out_scale_k = None
        out_scale_v = None
        if KV_QUANT_MODE == "k4_pc":
            # 在线 R3 哈达玛旋转（与 4090 实验 QKRotationWrapper.forward 一致）:
            # 旋转 Q 和 K（同一个正交矩阵，QK^T 不变），把 K 变换到哈达玛基后再量化，
            # 平滑离群值、降低量化噪声。V 不旋转（实验 v_bits=16，V 保持 BF16）。
            query_states = fwht(query_states) / math.sqrt(HEAD_DIM)
            key_states = fwht(key_states) / math.sqrt(HEAD_DIM)
            # per-channel 对称 4bit K 量化 + 反量化（exp_k4_pc 语义，伪量化: 缓存不省显存）。
            key_states = quantize_k_per_channel(key_states)
        elif KV_QUANT_MODE == "k8_pc":
            # INT8 量化缓存: cache 里存 INT8 q + per-channel scale [D]。
            # 旋转 K（同 k4_pc，平滑离群值后量化更稳）；V 不旋转。
            query_states = fwht(query_states) / math.sqrt(HEAD_DIM)
            key_states = fwht(key_states) / math.sqrt(HEAD_DIM)
            if past_k is not None and past_v is not None:
                # decode 步: scale 由 prefill 确定后全程固定（KIVI 方式）。
                # 历史 K/V 是 INT8, 先反量化再参与注意力; 新 token 的 K/V 用固定 scale 量化写 cache。
                hist_k_hat = dequantize_k8(past_k, scale_k).transpose(1, 2)  # [B,H,past_seq,D]
                hist_v_hat = dequantize_k8(past_v, scale_v).transpose(1, 2)
                q_k_new = quantize_k8_s(key_states, scale_k)   # [B,H,1,D] INT8
                q_v_new = quantize_k8_s(value_states, scale_v)
                key_states = torch.cat([hist_k_hat, dequantize_k8(q_k_new, scale_k)], dim=2)
                value_states = torch.cat([hist_v_hat, dequantize_k8(q_v_new, scale_v)], dim=2)
                new_k = q_k_new.transpose(1, 2).contiguous()   # [B,1,H,D] INT8
                new_v = q_v_new.transpose(1, 2).contiguous()
            else:
                # prefill 步: 自算 per-channel scale, 量化 K/V 写 cache, scale 输出供后续 decode 复用。
                q_k, scale_k_out = quantize_k8(key_states)
                q_v, scale_v_out = quantize_k8(value_states)
                key_states = dequantize_k8(q_k, scale_k_out)
                value_states = dequantize_k8(q_v, scale_v_out)
                new_k = q_k.transpose(1, 2).contiguous()       # [B,S,H,D] INT8
                new_v = q_v.transpose(1, 2).contiguous()
                out_scale_k = scale_k_out                      # [D]
                out_scale_v = scale_v_out

        # KV cache update（none / k4_pc 路径: 缓存保持浮点）
        if KV_QUANT_MODE != "k8_pc":
            if past_k is not None and past_v is not None:
                # past_k: [batch, past_seq, kv_heads, head_dim] -> [batch, kv_heads, past_seq, head_dim]
                past_k_bth = past_k.transpose(1, 2)
                past_v_bth = past_v.transpose(1, 2)
                # Concatenate along seq dimension
                key_states = torch.cat([past_k_bth, key_states], dim=2)
                value_states = torch.cat([past_v_bth, value_states], dim=2)

            # Save new cache in [batch, seq, kv_heads, head_dim] format
            new_k = key_states.transpose(1, 2).contiguous()
            new_v = value_states.transpose(1, 2).contiguous()

        # Repeat KV for GQA
        key_states = repeat_kv(key_states, self.num_attention_heads // self.num_key_value_heads)
        value_states = repeat_kv(value_states, self.num_attention_heads // self.num_key_value_heads)

        # Attention
        attn_weights = torch.matmul(query_states, key_states.transpose(2, 3)) * self.scaling
        if attention_mask is not None:
            attn_weights = attn_weights + attention_mask
        attn_weights = torch.nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query_states.dtype)
        attn_output = torch.matmul(attn_weights, value_states)
        attn_output = attn_output.transpose(1, 2).contiguous()
        attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        attn_output = self.o_proj(attn_output)

        return attn_output, new_k, new_v, out_scale_k, out_scale_v

    @staticmethod
    def _rotate_half(x):
        """Rotate half the hidden dims of the input (for rotary embeddings)."""
        x1 = x[..., : x.shape[-1] // 2]
        x2 = x[..., x.shape[-1] // 2:]
        return torch.cat((-x2, x1), dim=-1)


class CustomLayer(nn.Module):
    """A single transformer layer with custom attention."""

    def __init__(self, layer, layer_idx):
        super().__init__()
        self.input_layernorm = layer.input_layernorm
        self.post_attention_layernorm = layer.post_attention_layernorm
        self.mlp = layer.mlp
        self.self_attn = CustomAttention(layer.self_attn, layer_idx)

    def forward(self, hidden_states, attention_mask, position_ids, cos, sin,
                past_k=None, past_v=None, scale_k=None, scale_v=None):
        residual = hidden_states
        hidden_states_norm = self.input_layernorm(hidden_states)

        attn_output, new_k, new_v, out_scale_k, out_scale_v = self.self_attn(
            hidden_states=hidden_states_norm,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cos=cos, sin=sin,
            past_k=past_k, past_v=past_v,
            scale_k=scale_k, scale_v=scale_v)

        hidden_states = residual + attn_output
        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = residual + hidden_states

        return hidden_states, new_k, new_v, out_scale_k, out_scale_v


class Embedding(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, input_ids):
        out = transformer.embed_tokens(input_ids)
        return out.float()


class Block(torch.nn.Module):
    """Prefill block: processes full sequence."""

    def __init__(self):
        super().__init__()
        self.custom_layers = nn.ModuleList([CustomLayer(layers[LAYER_IDX], LAYER_IDX)])
        self.rotary_emb = transformer.rotary_emb
        # Pre-compute cos, sin for the full sequence
        value_states = torch.randn((1, SEQ_LENGTH, HEAD_DIM))
        position_ids = torch.arange(SEQ_LENGTH, dtype=torch.long).unsqueeze(0)
        self.cos, self.sin = self.rotary_emb(value_states, position_ids)

    def forward(self, hidden_states, position_ids, attention_mask):
        past_ks = []
        past_vs = []
        scale_ks = []
        scale_vs = []
        cos = self.cos
        sin = self.sin
        for i in range(len(self.custom_layers)):
            layer = self.custom_layers[i]
            hidden_states, new_k, new_v, out_scale_k, out_scale_v = layer(
                hidden_states=hidden_states,
                attention_mask=attention_mask,
                position_ids=position_ids,
                cos=cos, sin=sin)
            past_ks.append(new_k)
            past_vs.append(new_v)
            if out_scale_k is not None:
                scale_ks.append(out_scale_k)
                scale_vs.append(out_scale_v)
        return hidden_states, past_ks, past_vs, scale_ks, scale_vs


class BlockCache(torch.nn.Module):
    """Decode block: processes 1 new token with history."""

    def __init__(self):
        super().__init__()
        self.custom_layers = nn.ModuleList([CustomLayer(layers[LAYER_IDX], LAYER_IDX)])
        self.rotary_emb = transformer.rotary_emb
        # 预计算完整 cos/sin 表（position 0..SEQ_LENGTH-1）
        value_states = torch.randn((1, SEQ_LENGTH, HEAD_DIM))
        position_ids_full = torch.arange(SEQ_LENGTH, dtype=torch.long).unsqueeze(0)
        self.cos, self.sin = self.rotary_emb(value_states, position_ids_full)
        # cos/sin shape: (1, SEQ_LENGTH, HEAD_DIM)

    def forward(self, hidden_states, position_ids, attention_mask, history_ks, history_vs,
                scale_ks=None, scale_vs=None):
        past_ks = []
        past_vs = []
        # 传完整 cos/sin 表, 由 layer 内按 position_ids gather（与 prefill 一致, 保证权重张量一致）
        cos = self.cos
        sin = self.sin
        for i in range(len(self.custom_layers)):
            layer = self.custom_layers[i]
            hidden_states, new_k, new_v, _, _ = layer(
                hidden_states=hidden_states,
                attention_mask=attention_mask,
                position_ids=position_ids,
                cos=cos, sin=sin,
                past_k=history_ks[i],
                past_v=history_vs[i],
                scale_k=scale_ks[i] if scale_ks is not None else None,
                scale_v=scale_vs[i] if scale_vs is not None else None)
            past_ks.append(new_k)
            past_vs.append(new_v)
        return hidden_states, past_ks, past_vs


class LmHeadWithTopK(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, hidden_states):
        hidden_states = transformer.norm(hidden_states)
        m_logits = origin_model.lm_head(hidden_states)
        _, token = torch.topk(m_logits.float(), 1)
        return token


class LmHead(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, hidden_states):
        hidden_states = transformer.norm(hidden_states)
        m_logits = origin_model.lm_head(hidden_states)
        return m_logits


class GreedyHead(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, m_logits):
        _, token = torch.topk(m_logits.float(), 1)
        return token


class PenaltySampleHead(torch.nn.Module):
    def __init__(self, top_k=50, min_tokens_to_keep=5):
        super().__init__()
        self.top_k = top_k
        self.min_tokens_to_keep = min_tokens_to_keep
        self.keep_matrix = torch.zeros((1, self.top_k), dtype=torch.bool)
        self.keep_matrix[0, :self.min_tokens_to_keep] = True

    def forward(self, m_logits, input_ids, top_p, temperature, penalty):
        logits = torch.gather(m_logits, 1, input_ids)
        logits = torch.where(logits < 0, logits * penalty, logits / penalty)
        m_logits.scatter_(1, input_ids, logits)
        logits, token = torch.topk(m_logits.float(), self.top_k)
        logits = logits / temperature
        cumulative_probs = logits.softmax(dim=1).cumsum(dim=1)
        mask = cumulative_probs < top_p
        mask = mask + self.keep_matrix
        filtered_logits = torch.where(mask, logits, torch.FloatTensor([-1000.]))
        probs = filtered_logits.softmax(dim=1)
        return probs, token


def convert_block():
    model = Block()
    hidden_states = torch.randn((1, SEQ_LENGTH, HIDDEN_SIZE)).to(dtype)
    position_ids = torch.arange(SEQ_LENGTH, dtype=torch.long).unsqueeze(0)
    attention_mask = torch.randn((1, 1, SEQ_LENGTH, SEQ_LENGTH)).to(dtype)

    input_names = ['input_states', 'position_ids', 'attention_mask']
    output_names = ['hidden_states']
    i = LAYER_IDX
    output_names.append(f'past_k{i}')
    output_names.append(f'past_v{i}')
    if KV_QUANT_MODE == "k8_pc":
        # INT8 量化缓存: prefill 额外输出每层 per-channel scale（供 decode 复用）
        output_names.append(f'scale_k{i}')
        output_names.append(f'scale_v{i}')

    torch.onnx.export(
        model, (hidden_states, position_ids, attention_mask),
        f'{folder}/block/block_{LAYER_IDX}.onnx',
        verbose=False,
        input_names=input_names,
        output_names=output_names,
        do_constant_folding=True,
        opset_version=15)


def convert_block_cache():
    model = BlockCache()
    hidden_states = torch.randn((1, 1, HIDDEN_SIZE)).to(dtype)
    position_ids = torch.zeros((1, 1), dtype=torch.long)
    attention_mask = torch.ones((1, 1, 1, SEQ_LENGTH + 1)).to(dtype)
    history_ks = []
    history_vs = []
    scale_ks = []
    scale_vs = []
    for i in [LAYER_IDX]:
        if KV_QUANT_MODE == "k8_pc":
            # cache 以 INT8 存储, 示例输入用 INT8 随机值; scale 必须为正
            history_ks.append(torch.randint(-128, 127,
                                            (1, SEQ_LENGTH, NUM_KEY_VALUE_HEADS, HEAD_DIM),
                                            dtype=torch.int8))
            history_vs.append(torch.randint(-128, 127,
                                            (1, SEQ_LENGTH, NUM_KEY_VALUE_HEADS, HEAD_DIM),
                                            dtype=torch.int8))
            scale_ks.append(torch.rand(HEAD_DIM) + 0.5)
            scale_vs.append(torch.rand(HEAD_DIM) + 0.5)
        else:
            history_ks.append(torch.randn((1, SEQ_LENGTH, NUM_KEY_VALUE_HEADS, HEAD_DIM)))
            history_vs.append(torch.randn((1, SEQ_LENGTH, NUM_KEY_VALUE_HEADS, HEAD_DIM)))
    input_names = ['input_states', 'position_ids', 'attention_mask']
    output_names = ['hidden_states']
    i = LAYER_IDX
    input_names.append(f'history_k{i}')
    output_names.append(f'past_k{i}')
    input_names.append(f'history_v{i}')
    output_names.append(f'past_v{i}')
    if KV_QUANT_MODE == "k8_pc":
        # decode 需要 scale 输入（prefill 定, 全程不变）; 输出不含 scale
        input_names.append(f'scale_k{i}')
        input_names.append(f'scale_v{i}')

    model_args = (hidden_states, position_ids, attention_mask, history_ks, history_vs)
    if KV_QUANT_MODE == "k8_pc":
        model_args = model_args + (scale_ks, scale_vs)

    torch.onnx.export(
        model, model_args,
        f'{folder}/cache/cache_{LAYER_IDX}.onnx',
        verbose=False,
        input_names=input_names,
        output_names=output_names,
        do_constant_folding=True,
        opset_version=15)


def convert_embedding():
    model = Embedding()
    input_ids = torch.tensor([range(SEQ_LENGTH)], dtype=torch.int32).to(device)
    module = torch.jit.trace(model.forward, input_ids)
    torch.jit.save(module, f'{folder}/embedding.pt')


def convert_lm_head_with_topk():
    model = LmHeadWithTopK()
    hidden_states = torch.randn(1, 1, HIDDEN_SIZE).float().to(device)
    module = torch.jit.trace(model.forward, hidden_states)
    torch.jit.save(module, f'{folder}/lm_head_with_topk.pt')


def convert_lm_head():
    model = LmHead()
    hidden_states = torch.randn(1, 1, HIDDEN_SIZE).to(dtype).to(device)
    module = torch.jit.trace(model.forward, hidden_states)
    torch.jit.save(module, f'{folder}/lm_head.pt')


def convert_greedy_head():
    model = GreedyHead()
    m_logits = torch.randn(1, VOCAB_SIZE)
    torch.onnx.export(
        model, (m_logits),
        f'{folder}/greedy_head.onnx',
        verbose=False,
        input_names=['m_logits'],
        output_names=['token'],
        do_constant_folding=True,
        opset_version=15)


def convert_penalty_sample_head():
    model = PenaltySampleHead()
    m_logits = torch.randn(1, VOCAB_SIZE)
    input_ids = torch.tensor([range(SEQ_LENGTH)])
    top_p = torch.tensor([0.8])
    temperature = torch.tensor([0.98])
    penalty = torch.tensor([0.98])
    torch.onnx.export(
        model, (m_logits, input_ids, top_p, temperature, penalty),
        f'{folder}/penalty_sample_head.onnx',
        verbose=False,
        input_names=['m_logits', 'input_ids', 'top_p', 'temperature', 'penalty'],
        output_names=['probs', 'token'],
        do_constant_folding=True,
        opset_version=15)


def build_prompt(query):
    return f'<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>\n<|im_start|>user\n{query}<|im_end|>\n<|im_start|>assistant\n'


def test_net_with_mask():
    embed = Embedding().to(device)
    fullblock = Block()
    fullcache = BlockCache()
    lm = LmHead()
    greedy_head = GreedyHead()
    query = "tell me about sophgo in ten word"
    print(query)
    promt = build_prompt(query)
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    ids = tokenizer.encode(promt)
    print("input ids:{}".format(ids))

    token_len = len(ids)
    ori_token_len = token_len
    ids = ids + (SEQ_LENGTH - token_len) * [0]
    input_ids = torch.tensor(ids).view(SEQ_LENGTH).to(device)
    out = embed(input_ids).view(1, SEQ_LENGTH, HIDDEN_SIZE)
    position_ids = list(range(token_len)) + (SEQ_LENGTH - token_len) * [0]
    position_ids = torch.tensor([position_ids]).to(device)
    attention_mask = torch.ones((SEQ_LENGTH, SEQ_LENGTH)).float() * -10000.0
    for i in range(token_len):
        for j in range(token_len):
            if j <= i:
                attention_mask[i][j] = 0.0
    attention_mask = attention_mask.view(1, 1, SEQ_LENGTH, SEQ_LENGTH).to(device)
    out, k_caches, v_caches = fullblock(out, position_ids, attention_mask)
    out = out[:, token_len - 1:token_len].view(1, 1, HIDDEN_SIZE)
    token = greedy_head(lm(out)).view(1)
    out_ids = []
    while int(token) != tokenizer.eos_token_id and token_len <= ori_token_len + 10:
        word = tokenizer.decode([int(token)])
        print(word, end="")
        token_len += 1
        out_ids.append(int(token))
        input_ids = torch.tensor([token]).to(device)
        out = embed(input_ids).view(1, 1, HIDDEN_SIZE)
        position_ids = torch.tensor([[token_len - 1]]).to(device)
        attention_mask = torch.zeros((1, 1, 1, SEQ_LENGTH + 1)).float().to(device)
        attention_mask[:, :, :, token_len:SEQ_LENGTH] = -10000.0
        out, k, v = fullcache(out, position_ids, attention_mask, k_caches, v_caches)
        for i in range(NUM_LAYERS):
            k_caches[i] = k[i]
            v_caches[i] = v[i]
        token = greedy_head(lm(out.to(dtype))).view(1)
    print("\noutput_ids:{}".format(out_ids))


# test_net_with_mask()

os.makedirs(folder, exist_ok=True)
os.makedirs(os.path.join(folder, 'block'), exist_ok=True)
os.makedirs(os.path.join(folder, 'cache'), exist_ok=True)

print('Convert block & block_cache')
convert_block()
convert_block_cache()

print('Convert embedding')
convert_embedding()

print('Convert lm_head')
if args.lmhead_with_topk:
    convert_lm_head_with_topk()
else:
    convert_lm_head()
    convert_greedy_head()
    convert_penalty_sample_head()

