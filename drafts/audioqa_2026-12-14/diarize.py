"""Stage 3: speaker diarization with pyannote ``speaker-diarization-community-1``.

Uses the *exclusive* output (one speaker at a time), which maps cleanly onto words.
The Hugging Face token comes from ``HF_TOKEN`` or ``~/.config/audio-qa/hf_token``;
it is never logged. Any failure degrades to a single ``SPEAKER_00`` turn.
"""

from __future__ import annotations

import logging
import os
import threading
from pathlib import Path

from .config import Settings
from .device import free_gpu, torch_device
from .ingest import read_wav

log = logging.getLogger(__name__)

TOKEN_FILE = Path("~/.config/audio-qa/hf_token").expanduser()
_lock = threading.Lock()
_pipeline = None
_load_error: str | None = None
last_status: dict = {"mode": "not-run"}


def _token() -> str | None:
    tok = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_TOKEN")
    if not tok and TOKEN_FILE.is_file():
        tok = TOKEN_FILE.read_text(encoding="utf-8").strip()
    return tok or None


def _load(settings: Settings):
    global _pipeline, _load_error
    if _pipeline is not None or _load_error is not None:
        return _pipeline
    try:
        import torch
        from pyannote.audio import Pipeline as PyannotePipeline

        pipe = PyannotePipeline.from_pretrained(settings.diarization_model, token=_token())
        if pipe is None:
            raise RuntimeError("model not accessible (gated? missing token?)")
        pipe.to(torch.device(torch_device()))
        _pipeline = pipe
    except Exception as exc:  # pragma: no cover - depends on local install
        _load_error = f"{type(exc).__name__}: {exc}".replace(_token() or "\0", "***")
        log.warning("diarization unavailable, using single speaker: %s", _load_error)
    return _pipeline


def _single(duration: float, reason: str) -> list[dict]:
    last_status.clear()
    last_status.update(mode="fallback", reason=reason)
    return [{"speaker": "SPEAKER_00", "start": 0.0, "end": float(duration)}]


def diarize(
    wav_path: str,
    num_speakers: int | None = None,
    min_speakers: int | None = None,
    max_speakers: int | None = None,
    settings: Settings | None = None,
) -> list[dict]:
    """Return non-overlapping speaker turns ``{'speaker', 'start', 'end'}`` sorted by start."""
    settings = settings or Settings()
    audio, sr = read_wav(wav_path)
    duration = len(audio) / sr
    if os.environ.get("AUDIOQA_DIARIZATION", "on").lower() in {"off", "0", "false"}:
        return _single(duration, "disabled")
    with _lock:
        pipe = _load(settings)
        if pipe is None:
            return _single(duration, _load_error or "unavailable")
        import torch

        kwargs = {k: v for k, v in dict(num_speakers=num_speakers, min_speakers=min_speakers,
                                        max_speakers=max_speakers).items() if v}
        # Pass the waveform in memory: avoids pyannote's torchcodec/FFmpeg decoding path.
        waveform = torch.from_numpy(audio.copy()).unsqueeze(0)
        try:
            out = pipe({"waveform": waveform, "sample_rate": sr}, **kwargs)
        except Exception as exc:  # pragma: no cover - runtime failure on device
            log.exception("diarization failed")
            return _single(duration, f"{type(exc).__name__}: {exc}")
    annotation = getattr(out, "exclusive_speaker_diarization", None) or getattr(
        out, "speaker_diarization", out
    )
    turns = [
        {"speaker": str(spk), "start": float(seg.start), "end": float(seg.end)}
        for seg, _, spk in annotation.itertracks(yield_label=True)
    ]
    turns.sort(key=lambda t: t["start"])
    turns = _relabel(turns)
    last_status.clear()
    last_status.update(mode="pyannote", speakers=len({t["speaker"] for t in turns}))
    if not turns:
        return _single(duration, "no speech found")
    return turns


def _relabel(turns: list[dict]) -> list[dict]:
    """Renumber speakers SPEAKER_00, SPEAKER_01... in order of first appearance."""
    mapping: dict[str, str] = {}
    for t in turns:
        if t["speaker"] not in mapping:
            mapping[t["speaker"]] = f"SPEAKER_{len(mapping):02d}"
        t["speaker"] = mapping[t["speaker"]]
    return turns


def unload() -> None:
    global _pipeline
    with _lock:
        _pipeline = None
    free_gpu()
