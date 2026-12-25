from __future__ import annotations

import logging
import multiprocessing
import os
import threading
from multiprocessing.connection import Connection
from pathlib import Path

from .errors import JobError, is_disk_full, job_message
from .paths import Paths

log = logging.getLogger(__name__)

CPU_THREADS = 12
CLOSEST = 2
PRIVACY = {
    "HF_HUB_DISABLE_TELEMETRY": "1", "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1", "HF_HUB_DISABLE_PROGRESS_BARS": "1", "DO_NOT_TRACK": "1",
    "LANGSMITH_TRACING": "false", "LANGSMITH_TRACING_V2": "false", "LANGCHAIN_TRACING": "false", "LANGCHAIN_TRACING_V2": "false",
    "TOKENIZERS_PARALLELISM": "false",
}
PROXY_EXCEPTIONS = ("no_proxy", "NO_PROXY")


def keep_private() -> None:
    os.environ.update(PRIVACY)
    hosts = ",".join(dict.fromkeys(filter(None, [*(os.environ.get(name) for name in PROXY_EXCEPTIONS), "127.0.0.1", "localhost"])))
    os.environ.update(dict.fromkeys(PROXY_EXCEPTIONS, hosts))


def _start(paths: Paths, name: str) -> None:
    keep_private()
    from .logs import configure

    configure(paths.logs / f"{name}.log")
    parent = multiprocessing.parent_process()

    def stop_with_parent() -> None:
        parent.join()
        os._exit(1)

    threading.Thread(target=stop_with_parent, daemon=True).start()


def models_main(pipe: Connection, root: str, gpu_uuid: str | None) -> None:
    os.environ["HF_HUB_OFFLINE"] = "1"
    if gpu_uuid:
        os.environ["CUDA_VISIBLE_DEVICES"] = gpu_uuid
    os.environ["OMP_NUM_THREADS"] = str(min(CPU_THREADS, os.cpu_count() or 1))
    paths = Paths(Path(root))
    _start(paths, "models")
    if not os.environ.get("AUDIOQA_FFMPEG"):
        import shutil

        if not shutil.which("ffmpeg"):
            import imageio_ffmpeg

            os.environ["AUDIOQA_FFMPEG"] = imageio_ffmpeg.get_ffmpeg_exe()
    from .models import ModelHost

    host = ModelHost(paths)
    serve(pipe, lambda job: run_model_job(host, job, pipe), paths.root)


def run_model_job(host, job: dict, pipe: Connection) -> dict:
    if job["type"] == "prepare":
        host.prepare_answers(job["host"])
        return {}
    if job["type"] == "ask":
        from dataclasses import asdict

        answer = host.ask(job["question"], job["recording_ids"], job["names"], job["host"],
                          lambda stage: pipe.send({"type": "progress", "stage": stage}), job["people"])
        return {"answer": answer.answer, "refusal_reason": answer.refusal_reason, "timings": answer.timings,
                "closest": [{"recording_id": h.recording_id, "start": h.start, "end": h.end} for h in answer.hits[:CLOSEST]],
                "citations": [asdict(c) for c in answer.citations]}
    if job["type"] == "transcribe":
        def on_audio(recording_id: str, duration_s: float) -> bool:
            pipe.send({"type": "audio", "recording_id": recording_id, "duration_s": duration_s})
            return pipe.recv()["continue"]

        result = host.transcribe(Path(job["path"]), job["name"], job["host"],
                                 lambda stage, fraction: pipe.send({"type": "progress", "stage": stage, "fraction": fraction}), on_audio)
        if result is None:
            return {"duplicate": True}
        transcript, peaks, warning = result
        return {"duplicate": False, "transcript": transcript.to_dict(), "peaks": peaks, "warning": warning}
    if job["type"] == "suggest":
        return {"questions": host.suggest(job["text"], job["count"], job["host"])}
    if job["type"] == "index":
        from audioqa.transcript import Transcript

        host.index_transcript(Transcript.from_dict(job["transcript"]), job["host"])
        return {}
    raise ValueError(f"unknown job {job['type']!r}")


def download_main(pipe: Connection, root: str, _gpu_uuid: str | None) -> None:
    paths = Paths(Path(root))
    _start(paths, "downloads")
    from . import downloads

    def run(job: dict) -> dict:
        def progress(done: int, total: int) -> None:
            pipe.send({"type": "progress", "done": done, "total": total})

        item = job["item"]
        if item == "runtime":
            downloads.fetch_runtime(paths, progress)
        elif item == "answers":
            downloads.fetch_answer_model(job["host"], job["size"], progress)
        else:
            downloads.fetch_repository(paths, downloads.repositories()[item], progress)
        return {}

    serve(pipe, run, paths.root)


def serve(pipe: Connection, run, folder: Path) -> None:
    from audioqa.ingest import IngestError

    while True:
        try:
            job = pipe.recv()
        except EOFError:
            return
        try:
            pipe.send({"type": "done", **run(job)})
        except (JobError, IngestError) as exc:
            log.warning("job failed: %s", exc)
            message = str(exc)
            pipe.send({"type": "failed", "message": message[:1].upper() + message[1:]})
        except Exception as exc:
            log.exception("job failed")
            pipe.send({"type": "failed", "message": job_message(exc, folder), "restart": not is_disk_full(exc, folder)})
