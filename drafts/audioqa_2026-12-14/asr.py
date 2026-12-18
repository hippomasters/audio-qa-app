"""Stage 2: speech recognition with faster-whisper (word timestamps + Silero VAD).

GPU: ``large-v3-turbo`` in int8_float16 (batched). CPU fallback: ``small`` in int8.
The model is loaded once per process and can be released with :func:`unload`.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable

from .config import Settings
from .device import free_gpu, has_cuda, preload_cuda_libs

log = logging.getLogger(__name__)

_lock = threading.Lock()
_model = None
_model_name: str | None = None
last_info: dict = {}


def _load(settings: Settings):
    global _model, _model_name
    if _model is not None:
        return _model
    preload_cuda_libs()
    from faster_whisper import WhisperModel

    if has_cuda():
        name, device, compute = settings.asr_model_gpu, "cuda", "int8_float16"
    else:
        name, device, compute = settings.asr_model_cpu, "cpu", "int8"
    log.info("loading faster-whisper %s on %s (%s)", name, device, compute)
    try:
        _model = WhisperModel(name, device=device, compute_type=compute)
    except Exception:
        if device == "cuda":
            log.exception("GPU ASR failed to load; falling back to CPU %s", settings.asr_model_cpu)
            name, device, compute = settings.asr_model_cpu, "cpu", "int8"
            _model = WhisperModel(name, device=device, compute_type=compute)
        else:
            raise
    _model_name = f"{name}/{device}/{compute}"
    return _model


def transcribe(
    wav_path: str,
    progress: Callable[[float], None] | None = None,
    cancel: Callable[[], bool] | None = None,
    settings: Settings | None = None,
) -> list[dict]:
    """Return a flat list of words ``{'word', 'start', 'end'}`` (seconds, file-relative)."""
    settings = settings or Settings()
    with _lock:
        model = _load(settings)
        kwargs = dict(
            language=settings.asr_language,
            word_timestamps=True,
            vad_filter=True,
            beam_size=5,
            condition_on_previous_text=False,
        )
        if model.device == "cuda":
            from faster_whisper import BatchedInferencePipeline

            segments, info = BatchedInferencePipeline(model=model).transcribe(
                wav_path, batch_size=8, **kwargs
            )
        else:
            segments, info = model.transcribe(wav_path, **kwargs)
        last_info.clear()
        last_info.update(language=info.language, duration=info.duration, model=_model_name)
        words: list[dict] = []
        for seg in segments:  # generator: decoding happens while we iterate
            if cancel and cancel():
                raise InterruptedError("cancelled")
            for w in seg.words or []:
                text = w.word
                if not text.strip():
                    continue
                words.append({"word": text, "start": float(w.start), "end": float(max(w.end, w.start))})
            if progress and info.duration:
                progress(min(1.0, seg.end / info.duration))
    words.sort(key=lambda w: w["start"])
    return words


def unload() -> None:
    """Release the Whisper model (frees VRAM for diarization / the LLM)."""
    global _model
    with _lock:
        _model = None
    free_gpu()
