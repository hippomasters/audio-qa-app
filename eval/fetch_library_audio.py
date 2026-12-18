"""Download the Mix-Headset audio of every library meeting (retries; the Edinburgh mirror answers HTTP 503 often).

Run from the repo root:  python eval/fetch_library_audio.py [SHARD NSHARDS]
A file counts as complete when its RIFF header length matches the file size.
"""
from __future__ import annotations

import json
import struct
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "eval" / "data"
URL = "https://groups.inf.ed.ac.uk/ami/AMICorpusMirror/amicorpus/{m}/audio/{m}.Mix-Headset.wav"


def complete(p: Path) -> bool:
    if not p.exists() or p.stat().st_size < 1000:
        return False
    with open(p, "rb") as f:
        head = f.read(8)
    if head[:4] != b"RIFF":
        return False
    return struct.unpack("<I", head[4:8])[0] + 8 == p.stat().st_size


def fetch(m: str, tag: str, tries: int = 600, delay: float = 3.0) -> bool:
    out = DATA / "audio" / f"{m}.wav"
    if complete(out):
        return True
    for k in range(tries):
        tmp = out.with_suffix(f".part{tag}")
        try:
            urllib.request.urlretrieve(URL.format(m=m), tmp)
            tmp.replace(out)
            if complete(out):
                return True
            print("  incomplete", m, flush=True)
            out.unlink(missing_ok=True)
        except Exception as e:  # noqa: BLE001
            if k % 20 == 0:
                print(f"  {m} try {k + 1}: {e}", flush=True)
            tmp.unlink(missing_ok=True)
        time.sleep(delay)
    return False


if __name__ == "__main__":
    shard, nsh = (int(sys.argv[1]), int(sys.argv[2])) if len(sys.argv) == 3 else (0, 1)
    lib = json.loads((DATA / "library.json").read_text())
    ids = [x["id"] for x in lib["meetings"]][shard::nsh]
    bad = []
    for m in ids:
        ok = fetch(m, str(shard))
        print(m, "ok" if ok else "FAILED", flush=True)
        if not ok:
            bad.append(m)
    print("missing:", bad)
    sys.exit(1 if bad else 0)
