#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""计时对比：H2O 开/关 在 L=300/500 时单次 forward_first_logits 耗时"""
import time, sys
import chat
from transformers import AutoTokenizer

BMODEL = "/workspace/qwen_gsr/qwen2.5-3b-k8pc-w4f16-seq512-1dev-dedup.bmodel"
CONFIG = "/workspace/qwen_gsr/config"
TEST = "/workspace/qwen_ppl_test/wikitext-2_test.txt"
DEV = 1

with open(TEST, "r", encoding="utf-8") as f:
    text = f.read()
tok = AutoTokenizer.from_pretrained(CONFIG, trust_remote_code=True)
ids = tok(text, return_tensors="np").input_ids[0]

for h2o in (0, 1):
    model = chat.Qwen()
    model.generation_mode = "greedy"
    model.init([DEV], BMODEL)
    model.h2o = (h2o == 1)
    model.h2o_heavy_budget = 0.1
    model.h2o_recent_budget = 0.1
    for L in (300, 500):
        prefix = ids[:L].tolist()
        # 预热
        model.forward_first_logits(prefix[:64])
        t0 = time.time()
        logits = model.forward_first_logits(prefix)
        dt = time.time() - t0
        print(f"[timing] h2o={h2o} L={L} dt={dt:.3f}s keep={model.h2o_keep_count}", flush=True)
    del model
print("[timing] done", flush=True)
