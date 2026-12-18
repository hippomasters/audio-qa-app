"""Kaggle kernel: reviewer 2 = google/gemma-4-31B-it (open weights), bitsandbytes NF4 4-bit, on 2x T4 with transformers.
Why not vLLM: on 2x T4 only ~2.6 GiB per GPU is left for KV cache after the 4-bit weights, i.e. ~6k tokens (measured), but packets are 3k-50k tokens.
Greedy decoding (temperature 0). Input /kaggle/input/*/packets.jsonl. Output /kaggle/working/reviewer_gemma.jsonl, run_info.json.
Shortest packets first; stops cleanly at TIME_LIMIT seconds; items not done are listed in run_info.json."""
import glob
__import__("os").environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import json
import os
import subprocess
import sys
import time

T0 = time.time()
TIME_LIMIT = 10.5 * 3600
LIMIT = int(os.environ.get("LIMIT", "0"))
print(subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv"], capture_output=True, text=True).stdout, flush=True)
r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "transformers", "accelerate", "bitsandbytes"], capture_output=True, text=True)
print("pip rc", r.returncode, r.stderr[-800:], flush=True)

import torch  # noqa: E402
import transformers  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig  # noqa: E402

MID = "google/gemma-4-31B-it"
print("versions torch", torch.__version__, "transformers", transformers.__version__, flush=True)
tok = AutoTokenizer.from_pretrained(MID)
bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True)
model = AutoModelForCausalLM.from_pretrained(MID, quantization_config=bnb, device_map="auto", max_memory={0: "8GiB", 1: "12GiB"}, dtype=torch.float16, attn_implementation="sdpa")
model.eval()
print("loaded", round(time.time() - T0), "s; mem GiB", [round(torch.cuda.memory_allocated(i) / 2**30, 1) for i in range(2)], flush=True)

pk = glob.glob("/kaggle/input/**/packets.jsonl", recursive=True)[0]
rows = [json.loads(line) for line in open(pk)]
rows.sort(key=lambda x: len(x["prompt"]))
if LIMIT:
    rows = rows[:LIMIT]


def parse_ok(t):
    a, b = t.find("{"), t.rfind("}")
    try:
        j = json.loads(t[a:b + 1])
        return isinstance(j, dict) and "verdicts" in j
    except Exception:  # noqa: BLE001
        return False


out = open("/kaggle/working/reviewer_gemma.jsonl", "w")
done, failed, ptoks, gtoks = [], [], 0, 0
for n, rw in enumerate(rows):
    if time.time() - T0 > TIME_LIMIT:
        break
    t = time.time()
    try:
        ids = tok.apply_chat_template([{"role": "user", "content": rw["prompt"]}], add_generation_prompt=True, return_tensors="pt", return_dict=True)
        ids = {k: v.to("cuda:0") for k, v in ids.items()}
        L = ids["input_ids"].shape[1]
        with torch.no_grad():
            g = model.generate(**ids, max_new_tokens=1100, do_sample=False, temperature=None, top_p=None, top_k=None)
        text = tok.decode(g[0, L:], skip_special_tokens=True)
        ptoks += L
        gtoks += g.shape[1] - L
        rec = {"id": rw["id"], "reviewer": "gemma-4-31B-it", "raw": text, "prompt_tokens": L, "new_tokens": int(g.shape[1] - L), "secs": round(time.time() - t, 1)}
        done.append(rw["id"])
    except Exception as e:  # noqa: BLE001
        torch.cuda.empty_cache()
        rec = {"id": rw["id"], "reviewer": "gemma-4-31B-it", "raw": "", "error": repr(e)[:400], "secs": round(time.time() - t, 1)}
        failed.append(rw["id"])
    out.write(json.dumps(rec) + "\n")
    out.flush()
    print("item", n + 1, "/", len(rows), rec["id"], rec.get("prompt_tokens"), rec.get("new_tokens"), rec["secs"], "s", rec.get("error", ""), flush=True)
    if n == 2 and not any(parse_ok(json.loads(line)["raw"]) for line in open("/kaggle/working/reviewer_gemma.jsonl")):
        print("EARLY ABORT: none of the first 3 outputs parses as the JSON verdict", flush=True)
        print(open("/kaggle/working/reviewer_gemma.jsonl").read()[:3000], flush=True)
        break
json.dump({"model": MID, "quant": "bitsandbytes nf4 double-quant, compute fp16", "gpus": "2x Tesla T4", "done": len(done), "failed": failed,
           "prompt_tokens": ptoks, "new_tokens": gtoks, "secs": round(time.time() - T0), "torch": torch.__version__, "transformers": transformers.__version__},
          open("/kaggle/working/run_info.json", "w"))
