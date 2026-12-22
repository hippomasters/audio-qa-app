"""Acceptance check with the real models on a computer with a graphics card.

``python tests/app/check_models.py RECORDING "Question one?" "Question two?"``
Adds the recording to an empty temporary library, asks the questions, and prints times and sources. No server is started.
"""

import subprocess
import sys
import tempfile
import time
from pathlib import Path

import psutil

from audioqa.app.database import Database
from audioqa.app.engine import Engine
from audioqa.app.events import EventBus
from audioqa.app.paths import Paths


class PrintingBus(EventBus):
    def __init__(self):
        super().__init__()
        self.started = time.monotonic()

    def publish(self, event):
        if event["type"] == "progress":
            left = event.get("remaining_s")
            print(f"  {time.monotonic() - self.started:6.1f} s  {event['stage']:8} {event.get('fraction', 0):5.0%}"
                  f"  {'' if left is None else f'{left:.1f} s left'}", flush=True)


def gpu_memory_mib() -> int:
    out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True)
    return max(int(line) for line in out.stdout.split())


def main_memory_mib() -> int:
    """Main memory of the application without files that the system can drop (Linux)."""
    total = 0
    for process in [psutil.Process(), *psutil.Process().children(recursive=True)]:
        try:
            status = Path(f"/proc/{process.pid}/status").read_text()
        except OSError:
            continue
        total += sum(int(line.split()[1]) for line in status.splitlines() if line.startswith(("RssAnon", "RssShmem")))
    return total >> 10


def wait(engine: Engine, finished) -> str:
    gpu = memory = 0
    while not finished():
        gpu, memory = max(gpu, gpu_memory_mib()), max(memory, main_memory_mib())
        time.sleep(0.05)
    return f"peak: GPU {gpu} MiB, main memory {memory} MiB"


def main() -> int:
    source, questions = Path(sys.argv[1]), sys.argv[2:]
    with tempfile.TemporaryDirectory(prefix="audio-qa-check-") as folder:
        paths = Paths(Path(folder))
        paths.create()
        bus = PrintingBus()
        engine = Engine(paths, Database(paths.database), bus)
        engine.start()
        try:
            wait(engine, lambda: engine.snapshot["setup"]["status"] != "checking")
            if not engine.ready:
                print(engine.gpu, engine.snapshot["setup"])
                return 1
            upload = paths.uploads / f"input{source.suffix}"
            upload.write_bytes(source.read_bytes())
            bus.started = time.monotonic()
            engine.add_import(source.name, upload)
            peak = wait(engine, lambda: not any(i["status"] in ("queued", "running") for i in engine.db.imports()))
            if failed := engine.db.imports():
                print(failed[0]["error"])
                return 1
            recording = engine.db.recordings()[0]
            print(f"Ready after {time.monotonic() - bus.started:.1f} s for {recording['duration_s'] / 60:.1f} min, {peak}")
            ok = True
            for question in questions:
                bus.started = time.monotonic()
                job = engine.add_question(recording["id"], question, [recording["id"]])
                peak = wait(engine, lambda job=job: engine.db.question(job)["status"] in ("done", "failed"))
                q = engine.db.question(job)
                ok &= q["status"] == "done"
                times = {k: round(v, 2) for k, v in (q["timings"] or {}).items()}
                print(f"\n{question}\n  {time.monotonic() - bus.started:.1f} s, {peak}, {q['outcome'] or q['error']}, {times}"
                      f"\n  {q['answer']}")
                for c in q["citations"]:
                    print(f"  passage {c['passage_start']:.0f} s, plays from {c['play_from']:.0f} s")
                    for line in c["lines"]:
                        print(f"    {line['speaker']}: {line['text']}")
            return 0 if ok else 1
        finally:
            engine.stop()
            for log in paths.logs.glob("*.log"):
                print(log.read_text()[-3000:])


if __name__ == "__main__":
    sys.exit(main())
