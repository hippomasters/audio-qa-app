"""Transcribe every library meeting with the decided speech stack (Cohere Transcribe 2.0 + Nemotron-3-Diarization).

Run on the laptop GPU, from the repo root, under fan max:
  bench/run-env.sh .venv/bin/python -I eval/library_transcribe.py [--wait-minutes N]

Writes eval/results/transcripts_library/<meeting>.json|.txt and eval/results/runs/library.json (timings per meeting).
The 4 dev meetings are copied from eval/results/transcripts (same stack, same settings) and not run again.
Meetings whose audio file is not complete yet are skipped; the job waits for the downloads (--wait-minutes).
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))

import fetch_library_audio as fla  # noqa: E402
import thermal  # noqa: E402

DATA = ROOT / "eval" / "data"
RES = ROOT / "eval" / "results"
OUT = RES / "transcripts_library"
DEV = ["ES2004a", "IS1009a", "TS3003a", "EN2002a"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--wait-minutes", type=float, default=0.0)
    args = ap.parse_args()
    from audioqa import Settings, Transcriber

    lib = [m["id"] for m in json.loads((DATA / "library.json").read_text())["meetings"]]
    OUT.mkdir(parents=True, exist_ok=True)
    for m in DEV:
        for ext in ("json", "txt"):
            src, dst = RES / "transcripts" / f"{m}.{ext}", OUT / f"{m}.{ext}"
            if src.exists() and not dst.exists():
                shutil.copy(src, dst)
    runs_path = RES / "runs" / "library.json"
    record = json.loads(runs_path.read_text()) if runs_path.exists() else {"stack": "decided (library)", "runs": [], "dev_copied": DEV}
    cache = Path(tempfile.mkdtemp(prefix="audioqa-lib-"))
    t = None
    deadline = time.time() + 60 * args.wait_minutes
    try:
        while True:
            todo = [m for m in lib if not (OUT / f"{m}.json").exists()]
            ready = [m for m in todo if fla.complete(DATA / "audio" / f"{m}.wav")]
            if not todo:
                break
            if not ready:
                if time.time() > deadline:
                    print("no more audio ready; missing:", todo, flush=True)
                    break
                time.sleep(20)
                continue
            if t is None:
                t = Transcriber(settings=Settings(cache_dir=cache), measure_vram=True)
                load = t.load()
                record["load_s"] = load
                record["load_vram_peak_mib"] = t.load_vram_peak_mib
                record["asr_batch_size"] = t.settings.asr_batch_size
                print("LOAD", json.dumps(load), flush=True)
            m = ready[0]
            thermal.guard()
            for stale in (cache / "wav").glob("*.wav") if (cache / "wav").exists() else []:
                stale.unlink()
            tr = t.transcribe(DATA / "audio" / f"{m}.wav", display_name=f"{m}.wav")
            (OUT / f"{m}.json").write_text(tr.to_json())
            (OUT / f"{m}.txt").write_text(tr.to_txt())
            run = {"file": m, "audio_s": tr.duration_s, "timings": tr.timings, "words": len(tr.words),
                   "segments": len(tr.segments), "speakers": len(tr.speakers), "cpu_c_after": thermal.cpu_package_c()}
            record["runs"].append(run)
            record["thermal_paused_s"] = thermal.paused_total()
            runs_path.parent.mkdir(parents=True, exist_ok=True)
            runs_path.write_text(json.dumps(record, indent=1))
            print("RUN", json.dumps(run), flush=True)
    finally:
        if t is not None:
            t.unload()
        shutil.rmtree(cache, ignore_errors=True)
    print("DONE", len(list(OUT.glob("*.json"))), "transcripts", flush=True)


if __name__ == "__main__":
    main()
