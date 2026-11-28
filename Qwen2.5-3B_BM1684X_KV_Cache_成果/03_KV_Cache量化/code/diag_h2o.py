#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""H2O 段错误定位：逐 prefix 长度调用 forward_first_logits，打印崩溃点"""
import faulthandler
import sys

faulthandler.enable()

import chat
import numpy as np
from transformers import AutoTokenizer

BMODEL = "/workspace/qwen_gsr/qwen2.5-3b-k8pc-w4f16-seq512-1dev-dedup.bmodel"
CONFIG = "/workspace/qwen_gsr/config"
TEST = "/workspace/qwen_ppl_test/wikitext-2_test.txt"
DEV = 1

with open(TEST, "r", encoding="utf-8") as f:
    text = f.read()
tok = AutoTokenizer.from_pretrained(CONFIG, trust_remote_code=True)
ids = tok(text, return_tensors="np").input_ids[0]

model = chat.Qwen()
model.generation_mode = "greedy"
model.init([DEV], BMODEL)

h2o = sys.argv[1] if len(sys.argv) > 1 else "0"
model.h2o = (h2o == "1")
model.h2o_heavy_budget = 0.1
model.h2o_recent_budget = 0.1
print(f"[diag] h2o={model.h2o}", flush=True)

lens = list(range(2, 512, 16))
for L in lens:
    prefix = ids[:L].tolist()
    try:
        logits = model.forward_first_logits(prefix)
        print(f"[diag] L={L} OK logits_len={len(logits)} keep_count={model.h2o_keep_count}", flush=True)
    except Exception as e:
        print(f"[diag] L={L} EXC {e}", flush=True)
print("[diag] done", flush=True)
