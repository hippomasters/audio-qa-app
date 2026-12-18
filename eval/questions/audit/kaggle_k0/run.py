"""Kaggle kernel: reviewer 2 = google/gemma-4-31B-it (open weights), bitsandbytes NF4 4-bit, 2x T4, transformers, greedy.
Compact map-reduce packets (packets_gemma_<SHARD>.jsonl): map = passage reader, reduce = rubric verdict.
Output /kaggle/working/reviewer_gemma.jsonl and run_info.json. Stops cleanly at TIME_LIMIT; unfinished ids go to run_info.json."""
import glob
import os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import json
import subprocess
import sys
import time

SHARD = 0
T0 = time.time()
TIME_LIMIT = 10.8 * 3600
print(subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv"], capture_output=True, text=True).stdout, flush=True)
r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "transformers", "accelerate", "bitsandbytes"], capture_output=True, text=True)
print("pip rc", r.returncode, r.stderr[-500:], flush=True)

import torch  # noqa: E402
import transformers  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig  # noqa: E402

MID = "google/gemma-4-31B-it"
tok = AutoTokenizer.from_pretrained(MID)
bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True)
model = AutoModelForCausalLM.from_pretrained(MID, quantization_config=bnb, device_map="auto", max_memory={0: "8GiB", 1: "12GiB"}, dtype=torch.float16, attn_implementation="sdpa")
model.eval()
print("loaded", round(time.time() - T0), "s; mem GiB", [round(torch.cuda.memory_allocated(i) / 2**30, 1) for i in range(2)], flush=True)

pk = glob.glob(f"/kaggle/input/**/packets_gemma_{SHARD}.jsonl", recursive=True)[0]
rows = [json.loads(line) for line in open(pk)]
LIMIT = int(os.environ.get("LIMIT", "0"))
if LIMIT:
    rows = rows[:LIMIT]


def gen(prompt, max_new):
    ids = tok.apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True, return_tensors="pt", return_dict=True)
    ids = {k: v.to("cuda:0") for k, v in ids.items()}
    L = ids["input_ids"].shape[1]
    with torch.no_grad():
        g = model.generate(**ids, max_new_tokens=max_new, do_sample=False, temperature=None, top_p=None, top_k=None)
    return tok.decode(g[0, L:], skip_special_tokens=True), L, g.shape[1] - L


def parse_ok(t):
    a, b = t.find("{"), t.rfind("}")
    try:
        j = json.loads(t[a:b + 1])
        return isinstance(j, dict) and "verdicts" in j
    except Exception:  # noqa: BLE001
        return False


def safe_gen(prompt_fn, max_new):
    """prompt_fn(scale): prompt text; on CUDA OOM retry with a shorter prompt (scale 1.0 -> 0.6 -> 0.35)."""
    err = None
    for scale in (1.0, 0.6, 0.35):
        try:
            return gen(prompt_fn(scale), max_new) + (scale,)
        except torch.cuda.OutOfMemoryError as e:
            err = repr(e)[:200]
            torch.cuda.empty_cache()
    raise RuntimeError("OOM after shrink: " + err)


out = open("/kaggle/working/reviewer_gemma.jsonl", "w")
done, failed, ptoks, gtoks = [], [], 0, 0
for n, rw in enumerate(rows):
    if time.time() - T0 > TIME_LIMIT:
        break
    t = time.time()
    rec = {"id": rw["id"], "reviewer": "gemma-4-31B-it", "map": []}
    try:
        for m in rw["maps"]:
            txt, L, G, sc = safe_gen(lambda s, m=m: m["text"] if s == 1.0 else m["text"][: int(len(m["text"]) * s)] + "\n(passage cut)\n" + m["text"][m["text"].rfind("Question:"):], 220)
            ptoks += L
            gtoks += G
            rec["map"].append(txt[:1500])
        findings = ""
        if rw["maps"]:
            findings = "\nPASSAGE FINDINGS (first-pass reader, one entry per batch of passages; JSON each):\n" + "\n".join(f"- batch {i + 1}: {x}" for i, x in enumerate(rec["map"])) + "\n"
        txt, L, G, sc = safe_gen(lambda s: rw["head"] + (rw["body"] if s == 1.0 else rw["body"][: int(len(rw["body"]) * s)]) + findings + rw["note"] + "\nNow audit this item. Output the JSON object only.\n", 900)
        ptoks += L
        gtoks += G
        rec.update({"raw": txt, "prompt_tokens": L, "new_tokens": G, "scale": sc})
        done.append(rw["id"])
    except Exception as e:  # noqa: BLE001
        torch.cuda.empty_cache()
        rec.update({"raw": "", "error": repr(e)[:400]})
        failed.append(rw["id"])
    rec["secs"] = round(time.time() - t, 1)
    out.write(json.dumps(rec) + "\n")
    out.flush()
    print("item", n + 1, "/", len(rows), rec["id"], rec.get("prompt_tokens"), rec.get("new_tokens"), rec["secs"], "s", rec.get("scale"), rec.get("error", ""), flush=True)
    if n == 2 and not any(parse_ok(json.loads(line).get("raw", "")) for line in open("/kaggle/working/reviewer_gemma.jsonl")):
        print("EARLY ABORT: none of the first 3 outputs parses", flush=True)
        print(open("/kaggle/working/reviewer_gemma.jsonl").read()[:3000], flush=True)
        break
json.dump({"model": MID, "quant": "bitsandbytes nf4 double-quant, compute fp16", "gpus": "2x Tesla T4", "shard": SHARD, "done": len(done), "failed": failed,
           "not_run": [r["id"] for r in rows if r["id"] not in done and r["id"] not in failed], "prompt_tokens": ptoks, "new_tokens": gtoks,
           "secs": round(time.time() - T0), "torch": torch.__version__, "transformers": transformers.__version__}, open("/kaggle/working/run_info.json", "w"))
