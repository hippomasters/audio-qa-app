"""LangChain A/B generation test (PLAN.md, rows R3 and R4).

Cloud (Kaggle 2x T4): arms a0, a0r, a1, a2 on all 119 development questions.
Laptop (--local-data): arms a0, a1, a2 on the fixed 60-question subset, for latency, under the thermal guard.
a0/a0r = current HTTP client (answer.generate_answer); a1 = ChatOllama with the same schema and parser;
a2 = ChatPromptTemplate | ChatOllama.with_structured_output(AnswerModel). Arm order rotates per question.
"""
import argparse
import concurrent.futures
import hashlib
import json
import os
import subprocess
import sys
import tarfile
import time
from pathlib import Path
from types import SimpleNamespace
from urllib.request import urlopen

MODEL, DIGEST, OLLAMA = "qwen3.5:9b", "56671c2ab938", "0.40.23"
PINS = ["langchain-core==1.9.5", "langchain-ollama==1.2.0", "langchain-classic==1.1.0", "ollama==0.6.5", "sqlite-vec==0.1.9"]


def get(port, endpoint):
    with urlopen(f"http://127.0.0.1:{port}/api/{endpoint}", timeout=10) as r:
        return json.load(r)


def serve_cloud(out):
    gpu = subprocess.check_output(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], text=True).splitlines()
    if not gpu or len(gpu) > 2 or any("T4" not in g for g in gpu):
        raise RuntimeError(f"Expected one or two T4 GPUs, got {gpu}")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *PINS], check=True)
    os.environ["PATH"] = "/usr/local/bin:" + os.environ["PATH"]
    subprocess.run(["apt-get", "update", "-qq"], check=True)
    subprocess.run(["apt-get", "install", "-y", "-qq", "zstd", "pciutils"], check=True)
    installer = Path("/tmp/aqa-install-ollama.sh")
    subprocess.run(["curl", "-fsSL", "https://ollama.com/install.sh", "-o", str(installer)], check=True)
    with installer.open() as f:
        subprocess.run(["sh"], stdin=f, env=dict(os.environ, OLLAMA_VERSION=OLLAMA), check=True)
    ports = [11434 + i for i in range(len(gpu))]
    for i, port in enumerate(ports):
        env = dict(os.environ, OLLAMA_HOST=f"127.0.0.1:{port}", CUDA_VISIBLE_DEVICES=str(i), OLLAMA_NUM_PARALLEL="1")
        with (out / f"ollama-{i}.log").open("w") as f:
            subprocess.Popen(["ollama", "serve"], env=env, stdout=f, stderr=subprocess.STDOUT)
        for _ in range(40):
            try:
                get(port, "version")
                break
            except OSError:
                time.sleep(1)
        else:
            raise RuntimeError(f"Ollama did not start on {port}")
    subprocess.run(["ollama", "pull", MODEL], env=dict(os.environ, OLLAMA_HOST=f"127.0.0.1:{ports[0]}"), check=True)
    return ports, gpu


def arms_for(port, names):
    from audioqa import lc
    from audioqa.answer import JSON_SCHEMA, OllamaLLM, generate_answer
    host = f"http://127.0.0.1:{port}"
    base = OllamaLLM(model=MODEL, host=host)
    client = lc.make_chat(MODEL, host, fmt=JSON_SCHEMA)
    structured = lc.make_chat(MODEL, host)
    table = {"a0": lambda q, h: generate_answer(base, q, h), "a0r": lambda q, h: generate_answer(base, q, h),
             "a1": lambda q, h: lc.generate_client(client, q, h), "a2": lambda q, h: lc.generate_structured(structured, q, h)}
    return {n: table[n] for n in names}, base


def run_lane(out, rows, port, names, local):
    arms, base = arms_for(port, names)
    tags = {r["name"]: r["digest"] for r in get(port, "tags")["models"]}
    if not tags.get(MODEL, "").startswith(DIGEST):
        raise RuntimeError(f"Unexpected version of {MODEL}")
    base.generate("Reply OK.", "Ready?", None)
    running = next(x for x in get(port, "ps")["models"] if x["name"] == MODEL)
    meta = {"version": get(port, "version")["version"], "digest": tags[MODEL], "gpu_share": running["size_vram"] / running["size"]}
    if not local and (meta["version"] != OLLAMA or meta["gpu_share"] != 1):
        raise RuntimeError(f"Runtime differs from the plan: {meta}")
    if local:
        import thermal
    try:
        with (out / f"predictions-{port}.jsonl").open("x") as f:
            for j, (i, r) in enumerate(rows):
                if local:
                    thermal.guard()
                hits = [SimpleNamespace(**h) for h in r["hits"]]
                s = i % len(names)
                for arm in names[s:] + names[:s]:
                    if local:
                        # The arms send byte-identical prompts. Without this, the second and third arm reuse
                        # Ollama's cached prompt and look faster than a new question in the app.
                        base.generate("Reply with OK.", f"Cache reset {r['id']} {arm}", None)
                    raw, res = arms[arm](r["question"], hits)
                    f.write(json.dumps({"id": r["id"], "arm": arm, "raw": raw, "text": res.text, "ttft_s": res.ttft_s,
                                        "gen_s": res.total_s, "prompt_tokens": res.prompt_tokens,
                                        "output_tokens": res.output_tokens}) + "\n")
                    f.flush()
                if j % 10 == 0:
                    print(port, j, r["id"], flush=True)
    finally:
        base.unload()
    return meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--local-data", type=Path)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    local = a.local_data is not None
    data = a.local_data if local else next(Path("/kaggle/input").rglob("dev_inputs.jsonl")).parent
    out = a.out if local else Path("/kaggle/working")
    out.mkdir(parents=True, exist_ok=True)
    if local:
        sys.path[:0] = [str(Path(__file__).resolve().parents[3]), str(Path(__file__).resolve().parents[3] / "eval")]
    else:
        # Kaggle unpacks uploaded archives itself; accept the unpacked package or the archive.
        found = sorted(Path("/kaggle/input").rglob("audioqa/lc.py"))
        if found:
            sys.path.insert(0, str(found[0].parents[1]))
        else:
            pkg = Path("/kaggle/working/pkg")
            with tarfile.open(next(Path("/kaggle/input").rglob("audioqa.tar.gz"))) as t:
                t.extractall(pkg, filter="data")
            sys.path.insert(0, str(pkg))
        print("audioqa from", sys.path[0], flush=True)
    rows = [json.loads(l) for l in (data / "dev_inputs.jsonl").read_text().splitlines()]
    assert len(rows) == len({r["id"] for r in rows}) == 119
    rows = sorted(rows, key=lambda r: hashlib.sha256(("evidence-pilot-v1:" + r["id"]).encode()).digest())
    if local:
        if get(11434, "ps")["models"]:
            raise RuntimeError("A model is already loaded; not starting the laptop run")
        ports, gpu, names, rows = [11434], ["laptop"], ["a0", "a1", "a2"], rows[:60]
    else:
        ports, gpu = serve_cloud(out)
        names = ["a0", "a0r", "a1", "a2"]
    import langchain_core
    import langchain_ollama
    indexed = list(enumerate(rows))
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(ports)) as ex:
        futs = [ex.submit(run_lane, out, indexed[i::len(ports)], p, names, local) for i, p in enumerate(ports)]
        details = [f.result() for f in futs]
    got = [(r["id"], r["arm"]) for p in ports for r in map(json.loads, (out / f"predictions-{p}.jsonl").read_text().splitlines())]
    assert len(got) == len(set(got)) == len(rows) * len(names)
    (out / "run_info.json").write_text(json.dumps({
        "rows": len(rows), "arms": names, "predictions": len(got), "gpu": gpu, "details": details,
        "langchain_core": langchain_core.__version__, "langchain_ollama": getattr(langchain_ollama, "__version__", "1.2.0"),
        "inputs_sha256": hashlib.sha256((data / "dev_inputs.jsonl").read_bytes()).hexdigest()}, indent=2) + "\n")
    print("AB_COMPLETE", len(got), flush=True)


if __name__ == "__main__":
    main()
