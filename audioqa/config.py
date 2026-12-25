"""Settings for the speech pipeline. Every value has an environment override."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

SAMPLE_RATE = 16_000
# Tested commits of the Hugging Face models. A model that is not listed here loads its newest version.
REVISIONS = {
    "CohereLabs/cohere-transcribe-2.0": "e7a14c47621a0b2f905fe22e42f601ac0e218201",
    "nvidia/Nemotron-3-Diarization": "52a432672732425e4c19765b9fec9b5810e6f4ba",
    "microsoft/harrier-oss-v1-0.6b": "f9b9dc8d367d443f2479d27aa5d8d2850c0774ee",
    "Qwen/Qwen3-Reranker-0.6B": "e61197ed45024b0ed8a2d74b80b4d909f1255473",
}


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, default))
    except ValueError:
        return default


@dataclass
class Settings:
    # Input limits (ingest)
    max_upload_mb: int = field(default_factory=lambda: _env_int("AUDIOQA_MAX_UPLOAD_MB", 2048))
    max_duration_s: float = field(default_factory=lambda: _env_float("AUDIOQA_MAX_DURATION_S", 4 * 3600))
    # Where ingest keeps the normalised audio. One file per content hash.
    cache_dir: Path = field(
        default_factory=lambda: Path(os.environ.get("AUDIOQA_CACHE_DIR", "~/.cache/audio-qa")).expanduser()
    )
    # Model ids (Hugging Face). Decided stack = cohere + nemotron.
    cohere_model: str = field(default_factory=lambda: os.environ.get("AUDIOQA_COHERE_MODEL", "CohereLabs/cohere-transcribe-2.0"))
    nemotron_model: str = field(default_factory=lambda: os.environ.get("AUDIOQA_NEMOTRON_MODEL", "nvidia/Nemotron-3-Diarization"))
    # Baseline models (comparison only)
    whisper_model: str = field(default_factory=lambda: os.environ.get("AUDIOQA_WHISPER_MODEL", "Systran/faster-whisper-large-v3"))
    pyannote_model: str = field(default_factory=lambda: os.environ.get("AUDIOQA_PYANNOTE_MODEL", "pyannote/speaker-diarization-community-1"))
    # Diarizer used by Transcriber when none is passed: "nemotron" (decided) or "pyannote".
    diarizer: str = field(default_factory=lambda: os.environ.get("AUDIOQA_DIARIZER", "nemotron"))
    # Nemotron diarization: speaker probability above which a 10 ms frame counts as speech.
    # 0.5 is the model processor's own default; see the threshold table in eval/results/SPEECH.md.
    nemotron_threshold: float = field(default_factory=lambda: _env_float("AUDIOQA_NEMOTRON_THRESHOLD", 0.5))
    # Load from the local Hugging Face cache only (no network at run time).
    offline: bool = field(default_factory=lambda: os.environ.get("AUDIOQA_OFFLINE", "1") != "0")
    # Number of 35 s ASR chunks decoded in one GPU batch (VRAM / speed trade-off).
    # Default 8: see eval/results/SPEECH.md (batch sweep). Lower it if the GPU has less than 8 GiB.
    asr_batch_size: int = field(default_factory=lambda: _env_int("AUDIOQA_ASR_BATCH", 8))

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024
