"""
DFRot 校准数据生成（CPU 版，适配 Qwen2.5-3B）
收集每层 RMSNorm 输出的激活值，用于后续 Procrustes 旋转优化。

用法:
    python3 generate_calibration_cpu.py \
        --model /workspace/Qwen2.5-3B-Instruct \
        --nsamples 1 \
        --output_dir /workspace/qwen_dfrot/calibration
"""
import os
import pickle
import argparse

import torch
import numpy as np
from transformers import AutoModelForCausalLM, AutoTokenizer


def get_wikitext2_samples(tokenizer, nsamples=1, seqlen=512):
    """从 WikiText-2 获取校准样本（优先用本地文件）"""
    # 尝试本地文件
    local_paths = [
        "/workspace/qwen_opt_demo/wikitext-2_test.txt",
        "/workspace/wikitext-2_test.txt",
    ]
    text = None
    for p in local_paths:
        if os.path.exists(p):
            with open(p, "r", encoding="utf-8") as f:
                text = f.read()
            print(f"使用本地数据: {p}")
            break

    if text is None:
        # 从 HuggingFace 下载
        from datasets import load_dataset
        dataset = load_dataset("wikitext", "wikitext-2-raw-v1", split="train")
        text = "\n\n".join(dataset["text"])
        print("从 HuggingFace 下载 WikiText-2")

    # 分词并切成 seqlen 长度的块
    encodings = tokenizer(text, return_tensors="pt")
    input_ids = encodings.input_ids[0]
    total_len = input_ids.shape[0]

    samples = []
    for i in range(nsamples):
        start = i * seqlen
        end = start + seqlen
        if end > total_len:
            break
        samples.append(input_ids[start:end].unsqueeze(0))

    print(f"生成 {len(samples)} 个校准样本, seqlen={seqlen}")
    return samples


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="/workspace/Qwen2.5-3B-Instruct")
    parser.add_argument("--nsamples", type=int, default=1)
    parser.add_argument("--seqlen", type=int, default=512)
    parser.add_argument("--output_dir", type=str, default="/workspace/qwen_dfrot/calibration")
    args = parser.parse_args()

    print(f"加载模型: {args.model}")
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=torch.float32,
        trust_remote_code=True,
        device_map="cpu",
    )
    model.eval()

    # 获取校准数据
    samples = get_wikitext2_samples(tokenizer, args.nsamples, args.seqlen)

    # 注册 hook 收集 RMSNorm 输出
    rms_norm_outputs = {}
    handles = []

    def add_batch(name):
        def tmp(_, inp, out):
            if name in rms_norm_outputs:
                rms_norm_outputs[name].append(out.data.detach().cpu().numpy())
            else:
                rms_norm_outputs[name] = [out.data.detach().cpu().numpy()]
        return tmp

    # 找到所有 RMSNorm 层（Qwen2 用 Qwen2RMSNorm）
    for name, module in model.named_modules():
        if "norm" in name and "layers" in name:
            handles.append(module.register_forward_hook(add_batch(name)))

    print(f"注册了 {len(handles)} 个 RMSNorm hook")

    # 前向推理收集激活
    print("开始收集校准数据 ...")
    for i, sample in enumerate(samples):
        print(f"  样本 {i+1}/{len(samples)}")
        model(sample)

    for h in handles:
        h.remove()

    # 保存
    os.makedirs(args.output_dir, exist_ok=True)
    save_path = os.path.join(args.output_dir, "qwen2.5-3b_rmsnorm.pkl")
    with open(save_path, "wb") as f:
        pickle.dump(rms_norm_outputs, f)

    print(f"校准数据已保存: {save_path}")
    print(f"收集了 {len(rms_norm_outputs)} 层的激活")
    for k, v in list(rms_norm_outputs.items())[:3]:
        print(f"  {k}: shape={v[0].shape}")


if __name__ == "__main__":
    main()
