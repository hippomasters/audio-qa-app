"""Host: upload one run, start its Kaggle kernels, wait, download. Usage: launch.py <run name> [kernel parts, default AB]"""
import json
import os
import subprocess
import sys
import re
import time
from pathlib import Path

HERE = Path(__file__).parent; NAME = sys.argv[1]; PARTS = sys.argv[2] if len(sys.argv) > 2 else "AB"
RUN = HERE / "runs" / NAME; KG = str(Path.home() / ".local/bin/kaggle"); USER = "adityaeh"
DATA = f"{USER}/audioqa-v2-{NAME}-input"
env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "KAGGLE_API_TOKEN")}


def call(args, timeout=300):
    for attempt in range(4):
        try:
            r = subprocess.run([KG, *args], env=env, text=True, capture_output=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            continue
        if r.returncode and ("401" in r.stderr + r.stdout or "Connection" in r.stderr + r.stdout):
            time.sleep(15); continue
        return r
    raise RuntimeError("kaggle call failed: " + " ".join(args))


def safe(text):
    """Kaggle errors can repeat credentials: never log long opaque strings."""
    return re.sub(r"[\w-]{40,}", "<hidden>", text.strip())[-200:]


def slug(p):
    return f"{USER}/audioqa-v2-{NAME}-{p.lower()}"


(RUN / "data/dataset-metadata.json").write_text(json.dumps({"title": f"audioqa v2 {NAME} input", "id": DATA, "licenses": [{"name": "other"}]}))
for _ in range(5):
    r = call(["datasets", "create", "-p", str(RUN / "data")], 900); t = r.stdout + r.stderr
    if "being created" in t or "already in use" in t or "already exists" in t:
        print("DATASET_OK", flush=True); break
    time.sleep(20)
else:
    sys.exit("DATASET_FAILED")
for _ in range(60):
    if "ready" in call(["datasets", "status", DATA]).stdout:
        break
    time.sleep(10)
for p in PARTS:
    if call(["kernels", "status", slug(p)]).returncode == 0:
        print("ALREADY_PUSHED", p, flush=True); continue
    k = RUN / f"kernel_{p}"; k.mkdir(exist_ok=True)
    src = (HERE / "worker.py").read_text(); assert src.count('PART = "A"') == 1
    (k / "run.py").write_text(src.replace('PART = "A"', f'PART = "{p}"'))
    (k / "kernel-metadata.json").write_text(json.dumps({"id": slug(p), "title": f"audioqa v2 {NAME} {p.lower()}", "code_file": "run.py", "language": "python", "kernel_type": "script",
        "is_private": True, "enable_gpu": True, "enable_internet": True, "dataset_sources": [DATA], "competition_sources": [], "kernel_sources": []}))
    while True:
        r = call(["kernels", "push", "-p", str(k), "--accelerator", "NvidiaTeslaT4", "-t", "36000"]); t = r.stdout + r.stderr
        print("PUSH", p, safe(t), flush=True)
        if "successfully pushed" in t:
            break
        if "Maximum" not in t:
            sys.exit("PUSH_FAILED")
        time.sleep(300)
left = set(PARTS); last = {}
while left:
    time.sleep(60)
    for p in sorted(left):
        s = call(["kernels", "status", slug(p)]).stdout.strip()
        if s != last.get(p):
            print(time.strftime("%H:%M"), s, flush=True); last[p] = s
        if any(x in s for x in ("COMPLETE", "ERROR", "CANCEL")):
            out = RUN / f"out_{p}"; out.mkdir(exist_ok=True); call(["kernels", "output", slug(p), "-p", str(out)], 900); left.discard(p)
            print("DOWNLOADED", p, sorted(x.name for x in out.iterdir()), flush=True)
print("LAUNCH_DONE", flush=True)