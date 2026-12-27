"""Baseline stages for comparison only: faster-whisper large-v3 (ASR) and pyannote community-1.

They have the same interface as the decided stages (``load``, ``unload``, ``transcribe`` /
``diarize``), so ``Transcriber(asr=WhisperASR(), diarizer=PyannoteDiarizer())`` runs the baseline
through the same ingest, alignment and export code.
"""

from __future__ import annotations

from collections.abc import Callable

from .align import Turn
from .asr import resolve_model_path
from .config import Settings
from .gpu import free_gpu
from .transcript import Word


class WhisperASR:
    name = "faster-whisper-large-v3"

    def __init__(self, settings: Settings | None = None):
        self.settings = settings or Settings()
        self.model = None

    def load(self) -> None:
        if self.model is not None:
            return
        from faster_whisper import WhisperModel

        path = resolve_model_path(self.settings.whisper_model, self.settings.offline)
        self.model = WhisperModel(path, device="cuda", compute_type="float16", cpu_threads=4)

    def unload(self) -> None:
        self.model = None
        free_gpu()

    def transcribe(self, audio, progress: Callable[[float], None] | None = None) -> list[Word]:
        if self.model is None:
            self.load()
        segments, info = self.model.transcribe(
            audio, language="en", beam_size=5, word_timestamps=True, vad_filter=False
        )
        words: list[Word] = []
        for seg in segments:
            for w in seg.words or []:
                if w.word.strip():
                    words.append(Word(w.word.strip(), round(w.start, 3), round(max(w.end, w.start), 3)))
            if progress and info.duration:
                progress(min(1.0, seg.end / info.duration))
        return words


class PyannoteDiarizer:
    name = "pyannote-community-1"

    def __init__(self, settings: Settings | None = None):
        self.settings = settings or Settings()
        self.pipeline = None

    def load(self) -> None:
        if self.pipeline is not None:
            return
        import torch
        from pyannote.audio import Pipeline

        path = resolve_model_path(self.settings.pyannote_model, self.settings.offline)
        self.pipeline = Pipeline.from_pretrained(path).to(torch.device("cuda"))

    def unload(self) -> None:
        self.pipeline = None
        free_gpu()

    def diarize(self, audio, progress=None) -> list[Turn]:
        import torch

        if self.pipeline is None:
            self.load()
        with torch.inference_mode():
            result = self.pipeline({"waveform": torch.from_numpy(audio)[None], "sample_rate": 16000})
        turns = [
            Turn(str(spk), float(seg.start), float(seg.end))
            for seg, _, spk in result.speaker_diarization.itertracks(yield_label=True)
        ]
        turns.sort(key=lambda t: (t.start, t.end))
        return turns
