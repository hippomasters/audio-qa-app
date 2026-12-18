"""Run one reviewer over audit packets with `hermes chat` (host). Usage:
  python3 audit_run_reviewer.py <reviewer_name> <out.jsonl> <workers> <hermes chat provider/model args...>
Reads eval/questions/audit/work/packets.jsonl next to this script's repo; skips ids already in out.jsonl.
Each line of out: {"id","reviewer","model_args","raw","parsed"|null,"secs","error"?}
"""
import json
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACK = ROOT / "eval/questions/audit/work/packets.jsonl"
name, out, workers, *margs = sys.argv[1:]
out = Path(out)
workers = int(workers)
done = set()
if out.exists():
    for l in out.read_text().splitlines():
        r = json.loads(l)
        if r.get("parsed"):
            done.add(r["id"])
rows = [json.loads(l) for l in PACK.read_text().splitlines()]
todo = [r for r in rows if r["id"] not in done]
lock = threading.Lock()


def parse(txt):
    a, b = txt.find("{"), txt.rfind("}")
    if a < 0 or b < 0:
        return None
    try:
        j = json.loads(txt[a:b + 1])
    except Exception:
        return None
    return j if isinstance(j, dict) and "verdicts" in j and "overall" in j else None


def work(r):
    for attempt in range(3):
        t = time.time()
        with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False, dir="/tmp") as f:
            f.write(r["prompt"])
        try:
            p = subprocess.run(["hermes", "chat", "--query-file", f.name, "-Q", "--safe-mode", "--ignore-rules", *margs],
                               capture_output=True, text=True, timeout=900, cwd="/tmp")
            raw = p.stdout
            err = None if p.returncode == 0 else f"rc={p.returncode} {p.stderr[-300:]}"
        except Exception as e:  # timeout etc.
            raw, err = "", repr(e)
        Path(f.name).unlink(missing_ok=True)
        j = parse(raw)
        rec = {"id": r["id"], "reviewer": name, "model_args": margs, "raw": raw[-20000:], "parsed": j, "secs": round(time.time() - t, 1), "attempt": attempt}
        if err:
            rec["error"] = err
        if j or attempt == 2:
            with lock:
                with out.open("a") as fo:
                    fo.write(json.dumps(rec) + "\n")
            return


with ThreadPoolExecutor(workers) as ex:
    list(ex.map(work, todo))
print("finished", len(todo))
