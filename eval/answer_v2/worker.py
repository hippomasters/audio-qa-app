"""Kaggle runner: sends ready prompts to Ollama. Two graphics cards, one Ollama server and one list of arms for each.

Each arm starts with a check on six questions. An arm that fails the check is skipped, so it does not use the quota.
"""
import json
import os
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

VERSION = "0.40.22"
OUT = Path("/kaggle/working")


def api(port, ep, body=None, timeout=900):
    req = urllib.request.Request(f"http://127.0.0.1:{port}/api/{ep}", data=None if body is None else json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as f:
        return json.load(f)


def ask(port, arm, c, question):
    user = f"<transcript>\n{c['text']}\n</transcript>\n\nQuestion: {question}\n\nReply with the JSON object only."
    t = time.perf_counter()
    r = api(port, "chat", {"model": arm["model"], "stream": False, "think": False, "keep_alive": "60m", "format": arm["schema"],
                           "messages": [{"role": "system", "content": arm["system"]}, {"role": "user", "content": user}],
                           "options": {"num_ctx": arm["num_ctx"], "num_predict": arm["num_predict"], "seed": 0, "temperature": 0.0, **arm["options"]}})
    return {"text": r["message"].get("content") or "", "thinking": len(r["message"].get("thinking") or ""), "wall_s": time.perf_counter() - t,
            "prompt_s": r.get("prompt_eval_duration", 0) / 1e9, "gen_s": r.get("eval_duration", 0) / 1e9, "prompt_tokens": r.get("prompt_eval_count"),
            "output_tokens": r.get("eval_count"), "stop": r.get("done_reason")}


def valid(text):
    try:
        v = json.loads(text)
        return isinstance(v.get("answer"), str) and isinstance(v.get("citations"), list) and isinstance(v.get("answerable"), bool)
    except (ValueError, AttributeError):
        return False


def lane(n, arms, ctx, ids):
    port = 11434 + n
    for arm in arms:
        try:
            if not any(m["name"] == arm["model"] for m in api(port, "tags")["models"]):
                subprocess.run(["ollama", "pull", arm["model"]], env=dict(os.environ, OLLAMA_HOST=f"127.0.0.1:{port}"), check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            part = arm.get("part", [0, 1])
            mine = sorted(ids, key=lambda i: (ctx[i, arm["context"]]["group"], i))
            groups = sorted({ctx[i, arm["context"]]["group"] for i in mine}); keep = set(groups[part[0]::part[1]])
            mine = [i for i in mine if ctx[i, arm["context"]]["group"] in keep]
            rows, start = [], time.time()
            with open(OUT / f"{arm['name']}.{part[0]}.jsonl", "w") as f:
                for k, i in enumerate(mine):
                    c = ctx[i, arm["context"]]; rec = {"id": i, "arm": arm["name"], "error": None}
                    for attempt in range(2):
                        try:
                            rec.update(ask(port, arm, c, c["question"])); rec["error"] = None; break
                        except Exception as e:  # noqa: BLE001
                            rec["error"] = repr(e)[:300]; time.sleep(5)
                    rows.append(rec); f.write(json.dumps(rec) + "\n"); f.flush()
                    if k == 5:
                        ok = sum(valid(r.get("text", "")) for r in rows)
                        print("CHECK", arm["name"], ok, "/ 6 valid", api(port, "ps")["models"][0].get("size_vram"), [round(r.get("prompt_s", 0), 1) for r in rows], flush=True)
                        if ok < 4:
                            print("SKIP", arm["name"], rows[0], flush=True); break
                    if k % 50 == 0:
                        print("lane", n, arm["name"], k + 1, "/", len(mine), round(time.time() - start), "s", flush=True)
            print("ARM_DONE", arm["name"], part, len(rows), "errors", sum(bool(r["error"]) for r in rows), round(time.time() - start), "s", flush=True)
            api(port, "generate", {"model": arm["model"], "keep_alive": 0})
        except Exception as e:  # noqa: BLE001
            print("ARM_FAILED", arm["name"], repr(e)[:400], flush=True)


def main():
    data = next(Path("/kaggle/input").rglob("contexts.jsonl")).parent
    man = json.loads((data / "manifest.json").read_text())
    ctx = {(c["id"], c["context"]): c for c in map(json.loads, open(data / "contexts.jsonl"))}
    for cmd in (["apt-get", "update", "-qq"], ["apt-get", "install", "-y", "-qq", "zstd", "pciutils"]):
        subprocess.run(cmd, check=True)
    subprocess.run(["curl", "-fsSL", "https://ollama.com/install.sh", "-o", "/tmp/inst.sh"], check=True)
    subprocess.run(["sh", "/tmp/inst.sh"], env=dict(os.environ, OLLAMA_VERSION=VERSION), check=True)
    os.environ["PATH"] = "/usr/local/bin:" + os.environ["PATH"]
    servers = []
    for n in range(2):
        env = dict(os.environ, OLLAMA_HOST=f"127.0.0.1:{11434 + n}", CUDA_VISIBLE_DEVICES=str(n), OLLAMA_NUM_PARALLEL="1", OLLAMA_MODELS=f"/tmp/models{n}")
        servers.append(subprocess.Popen(["ollama", "serve"], env=env, stdout=open(f"/tmp/ollama-{n}.log", "w"), stderr=subprocess.STDOUT))
    for n in range(2):
        for _ in range(60):
            try:
                assert api(11434 + n, "version")["version"] == VERSION; break
            except OSError:
                time.sleep(1)
    kernel = os.environ.get("AQA_PART", PART)
    lanes = [[a for a in man["arms"] if a["kernel"] == kernel and a["lane"] == n] for n in range(2)]
    ts = [threading.Thread(target=lane, args=(n, lanes[n], ctx, man["ids"])) for n in range(2)]
    [t.start() for t in ts]; [t.join() for t in ts]
    for n, s in enumerate(servers):
        s.terminate(); lines = open(f"/tmp/ollama-{n}.log", errors="replace").read().splitlines()
        (OUT / f"ollama-{n}.tail.log").write_text("\n".join(lines[:200] + ["..."] + lines[-200:]))
    print("RUN_COMPLETE", flush=True)


PART = "A"
if __name__ == "__main__":
    main()
