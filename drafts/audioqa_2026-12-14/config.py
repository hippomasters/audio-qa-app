"""Runtime configuration. Every knob is an environment variable with a safe default."""

from __future__ import annotations

import os
from dataclasses import dataclass, field

# Privacy defaults: set before chromadb / huggingface libraries are imported anywhere.
os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("DO_NOT_TRACK", "1")


def _env(name: str, default: str) -> str:
    return os.environ.get(name, default)


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, default))
    except ValueError:
        return default


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except ValueError:
        return default


@dataclass
class Settings:
    # ASR (faster-whisper)
    asr_model_gpu: str = field(default_factory=lambda: _env("AUDIOQA_ASR_MODEL", "large-v3-turbo"))
    asr_model_cpu: str = field(default_factory=lambda: _env("AUDIOQA_ASR_MODEL_CPU", "small"))
    asr_language: str | None = field(default_factory=lambda: os.environ.get("AUDIOQA_LANGUAGE") or None)
    # Diarization (pyannote)
    diarization_model: str = field(
        default_factory=lambda: _env("AUDIOQA_DIARIZATION_MODEL", "pyannote/speaker-diarization-community-1")
    )
    # Retrieval
    embed_model: str = field(default_factory=lambda: _env("AUDIOQA_EMBED_MODEL", "BAAI/bge-large-en-v1.5"))
    rerank_model: str = field(default_factory=lambda: _env("AUDIOQA_RERANK_MODEL", "BAAI/bge-reranker-v2-m3"))
    candidates: int = field(default_factory=lambda: _env_int("AUDIOQA_CANDIDATES", 30))
    context_chunks: int = field(default_factory=lambda: _env_int("AUDIOQA_CONTEXT_CHUNKS", 6))
    # Refusal gate on the cross-encoder (sigmoid) score of the best chunk.
    refuse_below: float = field(default_factory=lambda: _env_float("AUDIOQA_REFUSE_BELOW", 0.05))
    # Generation (Ollama)
    ollama_url: str = field(default_factory=lambda: _env("OLLAMA_HOST", "http://127.0.0.1:11434"))
    llm_model: str = field(default_factory=lambda: _env("AUDIOQA_LLM", "qwen3.5:9b"))
    llm_timeout: float = field(default_factory=lambda: _env_float("AUDIOQA_LLM_TIMEOUT", 300.0))
    # Ingest limits
    max_upload_mb: int = field(default_factory=lambda: _env_int("AUDIOQA_MAX_UPLOAD_MB", 2048))
    max_duration_s: float = field(default_factory=lambda: _env_float("AUDIOQA_MAX_DURATION_S", 4 * 3600))

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024
