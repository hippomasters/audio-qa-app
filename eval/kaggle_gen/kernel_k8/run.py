"""Kaggle kernel: Stage 5 answer generation (quality runs) on 2x T4 with Ollama.
Second kernel: qwen3.5:9b k8 only, rows split over GPU 0 and GPU 1 (runs in parallel with kernel 1).
Same prompt code as the app (answer.py from the dataset), thinking off, temperature 0, num_ctx 8192, max 512 tokens.
Output /kaggle/working/gen_<model>_k<k>.jsonl (same record format as the laptop) and run_info.json (model digests, versions).
"""
import glob
import json
import os
import subprocess
import sys
import threading
import time
import urllib.request

T0 = time.time()
sh = lambda c: subprocess.run(c, shell=True, capture_output=True, text=True)  # noqa: E731
print(sh("nvidia-smi --query-gpu=name,memory.total --format=csv").stdout, flush=True)
# install Ollama: official script first, then the release archive (.tar.zst, then .tgz) as fallbacks
r = sh("apt-get update -q >/dev/null 2>&1; apt-get install -y -q zstd pciutils >/dev/null 2>&1; curl -fsSL https://ollama.com/install.sh | sh")
print("install.sh rc", r.returncode, (r.stdout + r.stderr)[-1500:], flush=True)
for url, cmd in (("https://github.com/ollama/ollama/releases/latest/download/ollama-linux-amd64.tar.zst", "zstd -d -c /tmp/o | tar -x -C /usr/local"),
                 ("https://github.com/ollama/ollama/releases/latest/download/ollama-linux-amd64.tgz", "tar -xzf /tmp/o -C /usr/local")):
    if sh("command -v ollama || ls /usr/local/bin/ollama").returncode == 0:
        break
    r = sh(f"curl -fL -o /tmp/o {url} && {cmd}")
    print("fallback", url, r.returncode, r.stderr[-400:], flush=True)
os.environ["PATH"] = "/usr/local/bin:" + os.environ["PATH"]
print(sh("ollama --version").stdout, sh("ollama --version").stderr[-300:], flush=True)

data = os.path.dirname(glob.glob("/kaggle/input/**/inputs.jsonl", recursive=True)[0])
sys.path.insert(0, data)
from answer import OllamaLLM, generate_answer  # noqa: E402

PORTS = {0: 11434, 1: 11435}
for gpu, port in PORTS.items():
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), OLLAMA_HOST=f"127.0.0.1:{port}", OLLAMA_KEEP_ALIVE="60m")
    subprocess.Popen(["ollama", "serve"], env=env, stdout=open(f"/kaggle/working/ollama_{gpu}.log", "w"), stderr=subprocess.STDOUT)
time.sleep(8)
for gpu, model in ((0, "qwen3.5:9b"), (1, "qwen3.5:9b")):
    r = sh(f"OLLAMA_HOST=127.0.0.1:{PORTS[gpu]} ollama pull {model}")
    print("pull", model, r.returncode, r.stderr[-300:], flush=True)


def tags(port):
    with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/tags", timeout=30) as r:
        return {m["name"]: m["digest"][:12] for m in json.loads(r.read())["models"]}


class Hit:
    def __init__(self, d):
        self.chunk_id, self.recording_id, self.start, self.end = d["chunk_id"], d["recording_id"], d["start"], d["end"]
        self.text, self.score, self.turns = d["text"], d["score"], d["turns"]


rows = [json.loads(line) for line in open(os.path.join(data, "inputs.jsonl"))]
LIMIT = int(os.environ.get("LIMIT", "0"))
if LIMIT:
    rows = rows[:LIMIT]


def run(port, model, k):
    llm = OllamaLLM(model=model, host=f"http://127.0.0.1:{port}", num_ctx=8192, max_tokens=512)
    tag = model.replace(":", "_").replace("/", "_")
    with open(f"/kaggle/working/gen_{tag}_k{k}.jsonl", "w") as f:
        for n, q in enumerate(rows):
            err = None
            try:
                raw, res = generate_answer(llm, q["question"], [Hit(h) for h in q["hits"][:k]])
            except Exception as e:  # noqa: BLE001
                raw, res, err = None, None, repr(e)
            f.write(json.dumps({"id": q["id"], "model": model, "k": k, "num_ctx": 8192, "raw": raw, "text": res.text if res else None,
                                "ttft_s": res.ttft_s if res else None, "gen_s": res.total_s if res else None,
                                "prompt_tokens": res.prompt_tokens if res else None, "output_tokens": res.output_tokens if res else None,
                                "error": err, "gpu": "Tesla T4", "t": time.time()}) + "\n")
            f.flush()
            if n % 50 == 0:
                print(model, k, n, res.total_s if res else err, flush=True)
    llm.unload()


# k8 kernel: qwen3.5:9b k8 split over both GPUs (even rows on GPU 0, odd rows on GPU 1)
def lane(gpu):
    llm_rows = rows[gpu::2]
    llm = OllamaLLM(model="qwen3.5:9b", host=f"http://127.0.0.1:{PORTS[gpu]}", num_ctx=8192, max_tokens=512)
    with open(f"/kaggle/working/gen_qwen3.5_9b_k8_part{gpu}.jsonl", "w") as f:
        for n, q in enumerate(llm_rows):
            err = None
            try:
                raw, res = generate_answer(llm, q["question"], [Hit(h) for h in q["hits"][:8]])
            except Exception as e:  # noqa: BLE001
                raw, res, err = None, None, repr(e)
            f.write(json.dumps({"id": q["id"], "model": "qwen3.5:9b", "k": 8, "num_ctx": 8192, "raw": raw, "text": res.text if res else None,
                                "ttft_s": res.ttft_s if res else None, "gen_s": res.total_s if res else None,
                                "prompt_tokens": res.prompt_tokens if res else None, "output_tokens": res.output_tokens if res else None,
                                "error": err, "gpu": "Tesla T4", "t": time.time()}) + "\n")
            f.flush()
            if n % 50 == 0:
                print("k8 gpu", gpu, n, res.total_s if res else err, flush=True)


th = [threading.Thread(target=lane, args=(g,)) for g in (0, 1)]
for t in th:
    t.start()
for t in th:
    t.join()
json.dump({"digests": {**tags(PORTS[0]), **tags(PORTS[1])}, "ollama": sh("ollama --version").stdout.strip(), "rows": len(rows),
           "secs": round(time.time() - T0)}, open("/kaggle/working/run_info.json", "w"), indent=1)
print("DONE", round(time.time() - T0), "s", flush=True)
