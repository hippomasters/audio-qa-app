"""Embedders. Both tested models are decoder-only with last-token pooling and L2 normalisation."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable

import numpy as np

QUERY_TASK = "Given a question about a meeting recording, retrieve the transcript passages that answer the question"


@dataclass(frozen=True)
class EmbedderSpec:
    key: str
    hf_id: str
    query_template: Callable[[str], str]
    dim: int = 1024


SPECS = {
    "qwen3-emb-0.6b": EmbedderSpec("qwen3-emb-0.6b", "Qwen/Qwen3-Embedding-0.6B", lambda q: f"Instruct: {QUERY_TASK}\nQuery:{q}"),
    "harrier-0.6b": EmbedderSpec("harrier-0.6b", "microsoft/harrier-oss-v1-0.6b", lambda q: f"Instruct: {QUERY_TASK}\nQuery: {q}"),
}


class HFEmbedder:
    """Loads a model on `device`. Use `unload()` before loading another model on the GPU."""

    def __init__(self, spec: EmbedderSpec, device: str = "cpu", max_length: int = 512, offline: bool = True,
                 revision: str | None = None):
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.spec, self.device, self.max_length = spec, device, max_length
        self.dtype = torch.float16 if device.startswith("cuda") else torch.float32
        self.tok = AutoTokenizer.from_pretrained(spec.hf_id, padding_side="left", revision=revision, local_files_only=offline)
        self.model = AutoModel.from_pretrained(spec.hf_id, dtype=self.dtype, revision=revision, local_files_only=offline).to(device).eval()

    def unload(self) -> None:
        import gc

        import torch

        del self.model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _encode(self, texts: list[str], batch_size: int) -> np.ndarray:
        import torch

        order = sorted(range(len(texts)), key=lambda i: -len(texts[i]))  # long first: stable memory use
        out = np.zeros((len(texts), self.spec.dim), dtype=np.float32)
        with torch.inference_mode():
            for a in range(0, len(texts), batch_size):
                idx = order[a : a + batch_size]
                enc = self.tok([texts[i] for i in idx], padding=True, truncation=True, max_length=self.max_length,
                               return_tensors="pt").to(self.device)
                h = self.model(**enc).last_hidden_state[:, -1]  # left padding: last position is the last real token
                h = torch.nn.functional.normalize(h.float(), dim=-1)
                out[idx] = h.cpu().numpy()
        return out

    def encode_documents(self, texts: list[str], batch_size: int = 16) -> np.ndarray:
        return self._encode(texts, batch_size)

    def encode_queries(self, questions: list[str], batch_size: int = 16) -> np.ndarray:
        return self._encode([self.spec.query_template(q) for q in questions], batch_size)

    def time_queries(self, questions: list[str]) -> tuple[np.ndarray, list[float]]:
        """One question at a time (the app case). Returns vectors and seconds per question."""
        vecs, secs = [], []
        for q in questions:
            t = time.perf_counter()
            vecs.append(self.encode_queries([q], 1)[0])
            secs.append(time.perf_counter() - t)
        return np.stack(vecs), secs


class FakeEmbedder:
    """Deterministic hashing embedder for CPU tests (no model download)."""

    def __init__(self, dim: int = 64):
        self.dim = dim
        self.spec = EmbedderSpec("fake", "fake", lambda q: q, dim)

    def _vec(self, text: str) -> np.ndarray:
        import re
        import zlib

        v = np.zeros(self.dim, dtype=np.float32)
        for w in re.findall(r"[a-z0-9']+", text.lower()):
            v[zlib.crc32(w.encode()) % self.dim] += 1.0
        n = np.linalg.norm(v)
        return v / n if n else v

    def encode_documents(self, texts, batch_size: int = 16):
        return np.stack([self._vec(t) for t in texts])

    def encode_queries(self, questions, batch_size: int = 16):
        return np.stack([self._vec(q) for q in questions])
