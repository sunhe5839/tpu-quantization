import time, json, argparse, sys
ap = argparse.ArgumentParser()
ap.add_argument("-m", required=True)
ap.add_argument("-c", required=True)
ap.add_argument("--chatdir", required=True)
ap.add_argument("--devid", default="0")
ap.add_argument("--max_tokens", type=int, default=100)
ap.add_argument("--tag", default="")
args = ap.parse_args()
if args.chatdir:
    sys.path.insert(0, args.chatdir)
import chat
from transformers import AutoTokenizer


def run(bmodel, config, devid, max_tokens, questions, tag):
    tok = AutoTokenizer.from_pretrained(config, trust_remote_code=True)
    model = chat.Qwen()
    model.init([int(d) for d in devid.split(",")], bmodel)
    model.generation_mode = "greedy"
    print("### " + tag + " LOADED", flush=True)
    for q in questions:
        hist = [{"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": q}]
        text = tok.apply_chat_template(hist, tokenize=False, add_generation_prompt=True)
        ids = tok(text).input_ids
        t0 = time.time()
        first_token = model.forward_first(ids)
        t1 = time.time()
        ftl = t1 - t0
        tokens = [first_token]
        t2 = time.time()
        while len(tokens) < max_tokens:
            t = model.forward_next()
            tokens.append(t)
            if t == tok.eos_token_id:
                break
        t3 = time.time()
        n = len(tokens)
        gen = t3 - t2
        row = {"tag": tag, "q": q, "prompt_tokens": len(ids), "ftl_s": round(ftl, 3),
               "gen_tokens": n, "per_token_s": round(gen / n, 4),
               "tps": round(n / gen, 2), "overall_tps": round(n / (t3 - t0), 2)}
        print("ROW " + json.dumps(row, ensure_ascii=False), flush=True)
    print("### " + tag + " DONE", flush=True)


questions = [
    "请介绍一下北京这座城市。",
    "1+1等于多少？",
    "什么是机器学习？",
    "请写一首关于春天的诗。",
    "解释一下量子计算的基本原理。",
]
run(args.m, args.c, args.devid, args.max_tokens, questions, args.tag)
