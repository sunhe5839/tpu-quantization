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

args = parser.parse_args()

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
                cos, sin, past_k=None, past_v=None):
        """
        hidden_states: [batch, seq, hidden_size]
        past_k, past_v: [batch, past_seq, kv_heads, head_dim] or None
        cos, sin: [batch, seq, head_dim] (from rotary_emb)
        Returns:
            - During prefill (past_k is None): (attn_output,)
            - During decode: (attn_output, new_k, new_v)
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

        # Apply rotary embeddings
        # cos, sin: [batch, seq, head_dim]
        cos_t = cos.unsqueeze(1)  # [batch, 1, seq, head_dim]
        sin_t = sin.unsqueeze(1)
        query_states = query_states * cos_t + self._rotate_half(query_states) * sin_t
        key_states = key_states * cos_t + self._rotate_half(key_states) * sin_t

        # KV cache update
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

        return attn_output, new_k, new_v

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
                past_k=None, past_v=None):
        residual = hidden_states
        hidden_states_norm = self.input_layernorm(hidden_states)

        attn_output, new_k, new_v = self.self_attn(
            hidden_states=hidden_states_norm,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cos=cos, sin=sin,
            past_k=past_k, past_v=past_v)

        hidden_states = residual + attn_output
        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = residual + hidden_states

        return hidden_states, new_k, new_v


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
        self.custom_layers = nn.ModuleList([CustomLayer(layers[i], i) for i in range(NUM_LAYERS)])
        self.rotary_emb = transformer.rotary_emb
        # Pre-compute cos, sin for the full sequence
        value_states = torch.randn((1, SEQ_LENGTH, HEAD_DIM))
        position_ids = torch.arange(SEQ_LENGTH, dtype=torch.long).unsqueeze(0)
        self.cos, self.sin = self.rotary_emb(value_states, position_ids)

    def forward(self, hidden_states, position_ids, attention_mask):
        past_ks = []
        past_vs = []
        cos = self.cos
        sin = self.sin
        for i in range(NUM_LAYERS):
            layer = self.custom_layers[i]
            hidden_states, new_k, new_v = layer(
                hidden_states=hidden_states,
                attention_mask=attention_mask,
                position_ids=position_ids,
                cos=cos, sin=sin)
            past_ks.append(new_k)
            past_vs.append(new_v)
        return hidden_states, past_ks, past_vs


class BlockCache(torch.nn.Module):
    """Decode block: processes 1 new token with history."""

    def __init__(self):
        super().__init__()
        self.custom_layers = nn.ModuleList([CustomLayer(layers[i], i) for i in range(NUM_LAYERS)])
        self.rotary_emb = transformer.rotary_emb
        # 预计算完整 cos/sin 表（position 0..SEQ_LENGTH-1）
        value_states = torch.randn((1, SEQ_LENGTH, HEAD_DIM))
        position_ids_full = torch.arange(SEQ_LENGTH, dtype=torch.long).unsqueeze(0)
        self.cos, self.sin = self.rotary_emb(value_states, position_ids_full)
        # cos/sin shape: (1, SEQ_LENGTH, HEAD_DIM)

    def forward(self, hidden_states, position_ids, attention_mask, history_ks, history_vs):
        past_ks = []
        past_vs = []
        # 按当前生成位置 position 从完整表 gather 对应的 cos/sin
        pos = position_ids.squeeze(0)  # (1,)
        cos = self.cos[:, pos, :]       # (1, 1, HEAD_DIM)
        sin = self.sin[:, pos, :]
        for i in range(NUM_LAYERS):
            layer = self.custom_layers[i]
            hidden_states, new_k, new_v = layer(
                hidden_states=hidden_states,
                attention_mask=attention_mask,
                position_ids=position_ids,
                cos=cos, sin=sin,
                past_k=history_ks[i],
                past_v=history_vs[i])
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
    for i in range(NUM_LAYERS):
        output_names.append(f'past_k{i}')
    for i in range(NUM_LAYERS):
        output_names.append(f'past_v{i}')

    torch.onnx.export(
        model, (hidden_states, position_ids, attention_mask),
        f'{folder}/block/block.onnx',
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
    for i in range(NUM_LAYERS):
        history_ks.append(torch.randn((1, SEQ_LENGTH, NUM_KEY_VALUE_HEADS, HEAD_DIM)))
        history_vs.append(torch.randn((1, SEQ_LENGTH, NUM_KEY_VALUE_HEADS, HEAD_DIM)))
    input_names = ['input_states', 'position_ids', 'attention_mask']
    output_names = ['hidden_states']
    for i in range(NUM_LAYERS):
        input_names.append(f'history_k{i}')
        output_names.append(f'past_k{i}')
    for i in range(NUM_LAYERS):
        input_names.append(f'history_v{i}')
        output_names.append(f'past_v{i}')

    torch.onnx.export(
        model, (hidden_states, position_ids, attention_mask, history_ks, history_vs),
        f'{folder}/cache/cache.onnx',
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