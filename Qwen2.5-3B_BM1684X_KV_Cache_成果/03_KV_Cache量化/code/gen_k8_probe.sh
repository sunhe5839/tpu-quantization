#!/bin/bash
# 探测 k8pc 生成用哪个 chat.so：分别试 qwen_ppl_test / qwen_ppl_opt / qwen_opt_demo
cd /workspace/qwen_probe
export LD_LIBRARY_PATH=/opt/sophon/libsophon-current/lib
BMODEL=/workspace/qwen_gsr/qwen2.5-3b-k8pc-w4f16-seq512-1dev-dedup.bmodel
CONFIG=/workspace/qwen_gsr/config

run_chat() {
  local chatdir=$1 dev=$2
  echo "########## chat_dir=$chatdir ##########"
  timeout 150 python3 - "$chatdir" "$dev" <<'PYEOF' 2>&1 | grep -vE "loader|opencv|import"
import sys, time
chat_dir = sys.argv[1]; dev = int(sys.argv[2])
sys.path.insert(0, chat_dir)
import chat
from transformers import AutoTokenizer
bm = "/workspace/qwen_gsr/qwen2.5-3b-k8pc-w4f16-seq512-1dev-dedup.bmodel"
cfg = "/workspace/qwen_gsr/config"
tok = AutoTokenizer.from_pretrained(cfg, trust_remote_code=True)
m = chat.Qwen()
try:
    m.num_layers = 36
except Exception as e:
    print("num_layers set fail", e)
m.generation_mode = "greedy"
try:
    m.init([dev], bm)
except Exception as e:
    print("INIT_FAIL", e); sys.exit(1)
print("LOAD_OK")
ids = tok("The capital of France is").input_ids
try:
    t0=time.time()
    token = m.forward_first(ids)
    print("FTL", f"{time.time()-t0:.3f}s", "token", token)
except Exception as e:
    print("FF_FAIL", e); sys.exit(1)
out=[]
t0=time.time()
try:
    while token != tok.eos_token_id and m.token_length < m.SEQLEN and len(out) < 20:
        out.append(token); token = m.forward_next()
    print("GEN", len(out), "tok", ("%.1f"%( (time.time()-t0)/len(out)*1000 )) if out else "0", "ms/tok")
    print("ANS", repr(tok.decode(out, skip_special_tokens=True)))
except Exception as e:
    print("GEN_FAIL", e)
print("DONE_CHAT", chat_dir)
PYEOF
}

run_chat /workspace/qwen_ppl_test/python_demo 1
run_chat /workspace/qwen_ppl_opt 1
run_chat /workspace/qwen_opt_demo 2
echo ALL_CHAT_PROBE_DONE