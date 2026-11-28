import sys
import os
import numpy as np
import time
from transformers import AutoTokenizer

# 加入 python_demo 路径
sys.path.insert(0, '/workspace/qwen_ppl_test/python_demo')

import chat

BMODEL = '/workspace/qwen_gsr/qwen2.5-3b-k8pc-w4f16-seq512-1dev-dedup.bmodel'
CONFIG = '/workspace/qwen_gsr/config'
DEVID = 1
PROMPT = '1加1等于几？'
MAX_NEW = 128

print('Loading tokenizer ...')
tok = AutoTokenizer.from_pretrained(CONFIG, trust_remote_code=True)

print('Loading model ...')
model = chat.Qwen()
model.init([DEVID], BMODEL)
print('SEQLEN =', model.SEQLEN, 'token_length =', model.token_length)

ids = tok.encode(PROMPT)
print('prompt tokens =', ids)

# 第一步: prefill + lm_head -> 完整 logits, host argmax
t0 = time.time()
logits = model.forward_first_logits(ids)
t1 = time.time()
first_token = int(np.argmax(logits))
model.push_token(first_token)
print(f'[first] token={first_token} ({tok.decode([first_token])!r}) prefill_ftl={t1-t0:.3f}s')

gen_tokens = [first_token]
while model.token_length < model.SEQLEN and len(gen_tokens) < MAX_NEW:
    logits = model.forward_next_logits()
    nxt = int(np.argmax(logits))
    model.push_token(nxt)
    gen_tokens.append(nxt)
    if nxt == tok.eos_token_id:
        print('[EOS] hit')
        break

print()
print('=== ANSWER ===')
print(tok.decode(gen_tokens))
print()
print('total gen tokens =', len(gen_tokens))
print('DONE')
