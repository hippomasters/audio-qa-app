"""Stage 6: hybrid retrieval index.

* Dense: LangChain ``Chroma`` vector store (persistent, cosine, telemetry off) over
  BGE embeddings.
* Sparse: BM25 (``rank_bm25``) over the same chunks, rebuilt in memory from SQLite.
* Fusion: Reciprocal Rank Fusion, which needs no score calibration between the two.
"""

from __future__ import annotations

import logging
import re
import threading
from collections.abc import Iterable, Sequence
from pathlib import Path

from langchain_core.embeddings import Embeddings

from . import config as _config  # noqa: F401  (sets telemetry env vars first)
from .device import torch_device

log = logging.getLogger(__name__)

BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
_STOP = set(
    "a an and are as at be but by do does did for from has have he her his i if in into is it its "
    "me my of on or our she so than that the their them then there these they this to too was we "
    "were what when where which who why will with you your about how can could would should".split()
)
_TOKEN = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    """Lower-case alphanumeric tokens without stop words; crude plural folding."""
    out = []
    for tok in _TOKEN.findall(text.lower()):
        if tok in _STOP:
            continue
        if len(tok) > 4 and tok.endswith("s") and not tok.endswith("ss"):
            tok = tok[:-1]
        out.append(tok)
    return out


def rrf(rankings: Sequence[Sequence[str]], k: int = 60) -> list[tuple[str, float]]:
    """Reciprocal Rank Fusion: ``score(d) = sum_r 1 / (k + rank_r(d))`` with 1-based ranks."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))


class BGEEmbeddings(Embeddings):
    """LangChain embeddings backed by sentence-transformers; loaded lazily, once."""

    def __init__(self, model_name: str = "BAAI/bge-large-en-v1.5", device: str | None = None):
        self.model_name = model_name
        self.device = device
        self._model = None
        self._lock = threading.Lock()
        self.query_prefix = BGE_QUERY_PREFIX if "bge" in model_name.lower() and "-en" in model_name.lower() else ""

    def _load(self):
        with self._lock:
            if self._model is None:
                from sentence_transformers import SentenceTransformer

                device = self.device or torch_device()
                model = SentenceTransformer(self.model_name, device=device)
                if device == "cuda":
                    model.half()
                self._model = model
        return self._model

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        model = self._load()
        return model.encode(texts, batch_size=32, normalize_embeddings=True, show_progress_bar=False).tolist()

    def embed_query(self, text: str) -> list[float]:
        model = self._load()
        return model.encode([self.query_prefix + text], normalize_embeddings=True)[0].tolist()


class HybridIndex:
    def __init__(self, persist_dir: str | Path, embeddings: Embeddings, chunk_source):
        """``chunk_source(recording_ids|None) -> list[chunk dict]`` supplies chunks for BM25."""
        import chromadb
        from chromadb.config import Settings as ChromaSettings
        from langchain_chroma import Chroma

        self._client = chromadb.PersistentClient(
            path=str(persist_dir), settings=ChromaSettings(anonymized_telemetry=False, allow_reset=False)
        )
        self.store = Chroma(
            client=self._client,
            collection_name="chunks",
            embedding_function=embeddings,
            collection_metadata={"hnsw:space": "cosine"},
        )
        self._chunk_source = chunk_source
        self._bm25_cache: dict = {}
        self._lock = threading.Lock()

    # -- writes ---------------------------------------------------------------------------
    def add(self, chunks: list[dict]) -> None:
        if not chunks:
            return
        self.store.add_texts(
            texts=[c["text"] for c in chunks],
            metadatas=[{
                "chunk_id": c["chunk_id"],
                "recording_id": c["recording_id"],
                "start": float(c["start"]),
                "end": float(c["end"]),
                "speakers": ",".join(c["speakers"]),
                "idx": int(c["idx"]),
            } for c in chunks],
            ids=[c["chunk_id"] for c in chunks],
        )
        self.invalidate()

    def delete(self, chunk_ids: Iterable[str]) -> None:
        ids = list(chunk_ids)
        if ids:
            self.store.delete(ids=ids)
        self.invalidate()

    def invalidate(self) -> None:
        with self._lock:
            self._bm25_cache.clear()

    # -- reads ----------------------------------------------------------------------------
    def dense(self, query: str, k: int, recording_ids: list[str] | None = None) -> list[tuple[str, float]]:
        flt = {"recording_id": {"$in": list(recording_ids)}} if recording_ids else None
        if self.store._collection.count() == 0:
            return []
        hits = self.store.similarity_search_with_score(query, k=k, filter=flt)
        # Chroma returns cosine *distance*; report similarity.
        out = []
        for doc, dist in hits:
            cid = doc.metadata.get("chunk_id") or doc.id
            if cid:
                out.append((cid, 1.0 - float(dist)))
        return out

    def sparse(self, query: str, k: int, recording_ids: list[str] | None = None) -> list[tuple[str, float]]:
        key = tuple(sorted(recording_ids)) if recording_ids else None
        with self._lock:
            entry = self._bm25_cache.get(key)
            if entry is None:
                from rank_bm25 import BM25Okapi

                chunks = self._chunk_source(recording_ids)
                ids = [c["chunk_id"] for c in chunks]
                corpus = [tokenize(c["text"]) or ["_"] for c in chunks]
                entry = (ids, BM25Okapi(corpus) if corpus else None)
                self._bm25_cache[key] = entry
        ids, bm25 = entry
        q = tokenize(query)
        if bm25 is None or not q:
            return []
        scores = bm25.get_scores(q)
        order = sorted(range(len(ids)), key=lambda i: -scores[i])[:k]
        return [(ids[i], float(scores[i])) for i in order if scores[i] > 0]

    def hybrid(self, query: str, k: int, recording_ids: list[str] | None = None) -> list[tuple[str, float]]:
        dense = self.dense(query, k, recording_ids)
        sparse = self.sparse(query, k, recording_ids)
        return rrf([[d for d, _ in dense], [s for s, _ in sparse]])[:k]
