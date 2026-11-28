#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""对照实验：同一脚本 3 种配置验证 H2O 实现正确性
  cfg0: h2o=False            期望 ppl≈10.27（基线一致）
  cfg1: h2o=True 100% 预算    期望 ppl≈10.27（全部保留 = 全因果）
  cfg2: h2o=True 20% 预算    期望严重退化（与 4090 512 窗口口径一致）
"""
import time, math, sys
import numpy as np
import chat
from transformers import AutoTokenizer

BMODEL = "/workspace/qwen_gsr/qwen2.5-3b-k8pc-w4f16-seq512-1dev-dedup.bmodel"
CONFIG = "/workspace/qwen_gsr/config"
TEST = "/workspace/qwen_ppl_test/wikitext-2_test.txt"
DEV = 1
MAXT = 700

def log_softmax(logits):
    x = np.asarray(logits, dtype=np.float64)
    x = x - x.max()
    return x - math.log(np.exp(x).sum())

with open(TEST, "r", encoding="utf-8") as f:
    text = f.read()
tok = AutoTokenizer.from_pretrained(CONFIG, trust_remote_code=True)
ids = tok(text, return_tensors="np").input_ids[0][:MAXT]

def run_cfg(h2o, hb, rb, tag):
    model = chat.Qwen()
    model.generation_mode = "greedy"
    model.init([DEV], BMODEL)
    model.h2o = h2o
    model.h2o_heavy_budget = hb
    model.h2o_recent_budget = rb
    nlls, lat = [], []
    t0all = time.time()
    for begin in range(0, MAXT - 1, 256):
        end = min(begin + 512, MAXT)
        window = ids[begin:end].tolist(); win_len = len(window)
        start_pos = max(1, win_len - 64)
        for pos in range(start_pos, win_len - 1):
            prefix = window[:pos + 1]; target = window[pos + 1]
            t0 = time.time()
            logits = model.forward_first_logits(prefix)
            lat.append(time.time() - t0)
            nlls.append(-log_softmax(logits)[target])
        print(f"  [{tag}] win [{begin}:{end}] n={len(nlls)} avg_lat={sum(lat)/len(lat):.2f}s",
              flush=True)
    ppl = math.exp(sum(nlls) / len(nlls))
    print(f"[RESULT] {tag}: ppl={ppl:.4f} n={len(nlls)} "
          f"avg_lat={sum(lat)/len(lat):.2f}s total={time.time()-t0all:.1f}s", flush=True)
    del model

run_cfg(False, 0.1, 0.1, "h2o=OFF")
run_cfg(True, 0.5, 0.5, "h2o=100pct")
run_cfg(True, 0.1, 0.1, "h2o=20pct")
print("ALL DONE", flush=True)
