"""Public interface of the speech pipeline.

    t = Transcriber()          # decided stack: Cohere Transcribe 2.0 + Nemotron-3-Diarization
    t.load()                   # once; models stay in GPU memory
    tr = t.transcribe("meeting.mp4", progress=lambda stage, frac: ...)
    tr.timings                 # seconds per stage

Stages run in this order: ingest, asr, diarize, align. ``progress(stage, fraction)`` is called
with ``fraction`` from 0.0 to 1.0 inside each stage, and once with 1.0 when the stage ends.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from pathlib import Path

from .align import align
from .asr import CohereASR
from .config import Settings
from .diarize import build_diarizer
from .gpu import VramMonitor, sync_cuda
from .ingest import Recording, ingest, read_wav
from .transcript import Transcript

STAGES = ("ingest", "asr", "diarize", "align")
ProgressFn = Callable[[str, float], None]


class Transcriber:
    def __init__(self, asr=None, diarizer=None, settings: Settings | None = None, measure_vram: bool = False):
        self.settings = settings or Settings()
        self.asr = asr or CohereASR(self.settings)
        self.diarizer = diarizer or build_diarizer(self.settings)
        self.measure_vram = measure_vram
        self.load_timings: dict[str, float] = {}
        self.load_vram_peak_mib: float | None = None

    def load(self) -> dict[str, float]:
        """Load both models onto the GPU (once). Returns the load time of each model in seconds."""
        if self.measure_vram:
            mon = VramMonitor()
            mon.__enter__()
        for key, stage in (("asr", self.asr), ("diarize", self.diarizer)):
            t0 = time.perf_counter()
            stage.load()
            sync_cuda()
            self.load_timings[key] = time.perf_counter() - t0
        if self.measure_vram:
            mon.__exit__(None, None, None)
            self.load_vram_peak_mib = mon.peak_mib
        return dict(self.load_timings)

    def unload(self) -> None:
        self.asr.unload()
        self.diarizer.unload()

    def transcribe(
        self, path: str | Path, progress: ProgressFn | None = None, display_name: str | None = None
    ) -> Transcript:
        """File (audio or video) -> speaker-aligned transcript. Loads the models if needed."""
        emit = progress or (lambda stage, frac: None)
        timings: dict[str, float] = {}
        t_all = time.perf_counter()
        mon = VramMonitor() if self.measure_vram else None
        if mon:
            mon.__enter__()
        try:
            emit("ingest", 0.0)
            t0 = time.perf_counter()
            rec: Recording = ingest(path, self.settings, display_name)
            audio, _ = read_wav(rec.wav_path)
            timings["ingest"] = time.perf_counter() - t0
            emit("ingest", 1.0)

            emit("asr", 0.0)
            t0 = time.perf_counter()
            words = self.asr.transcribe(audio, progress=lambda f: emit("asr", f))
            sync_cuda()
            timings["asr"] = time.perf_counter() - t0
            emit("asr", 1.0)

            emit("diarize", 0.0)
            t0 = time.perf_counter()
            if getattr(self.diarizer, "reports_progress", False):
                turns = self.diarizer.diarize(audio, progress=lambda f: emit("diarize", f))
            else:
                turns = self.diarizer.diarize(audio)
            sync_cuda()
            timings["diarize"] = time.perf_counter() - t0
            emit("diarize", 1.0)

            emit("align", 0.0)
            t0 = time.perf_counter()
            segments = align(words, turns, rec.id)
            timings["align"] = time.perf_counter() - t0
            emit("align", 1.0)
        finally:
            if mon:
                mon.__exit__(None, None, None)
        timings["total"] = time.perf_counter() - t_all
        timings["audio_s"] = rec.duration_s
        timings["rtf"] = timings["total"] / rec.duration_s
        if mon and mon.peak_mib is not None:
            timings["vram_peak_mib"] = mon.peak_mib
        return Transcript(
            recording_id=rec.id, name=rec.name, duration_s=rec.duration_s, segments=segments,
            models={"asr": self.asr.name, "diarization": self.diarizer.name}, timings=timings,
            turns=[{"speaker": t.speaker, "start": round(t.start, 3), "end": round(t.end, 3)} for t in turns],
        )
