"""Search methods on top of Store: BM25, dense, hybrid (own RRF), per-recording merge."""

from __future__ import annotations

from collections import defaultdict
from typing import Callable

import numpy as np

from .speakers import join_speaker, speaker_search
from .store import Hit, Store

RRF_K = 60


def rrf(lists: list[list[Hit]], k: int = 10, rrf_k: int = RRF_K, weights: list[float] | None = None,
        names: list[str] | None = None) -> list[Hit]:
    """Reciprocal Rank Fusion: score = sum(weight / (rrf_k + rank)), rank starts at 1."""
    weights = weights or [1.0] * len(lists)
    names = names or [f"list{i}" for i in range(len(lists))]
    fused: dict[str, float] = defaultdict(float)
    best: dict[str, Hit] = {}
    parts: dict[str, dict] = defaultdict(dict)
    for lst, w, name in zip(lists, weights, names):
        for rank, h in enumerate(lst, start=1):
            fused[h.chunk_id] += w / (rrf_k + rank)
            best.setdefault(h.chunk_id, h)
            parts[h.chunk_id][name] = h.score
    order = sorted(fused, key=lambda cid: (-fused[cid], cid))[:k]
    out = []
    for cid in order:
        h = best[cid]
        out.append(Hit(h.chunk_rowid, h.chunk_id, h.recording_id, h.start, h.end, h.text, fused[cid], h.turns, parts[cid]))
    return out


def bm25(store: Store, question: str, qvec=None, k: int = 10, recording_ids=None, **_) -> list[Hit]:
    return store.bm25_search(question, k, recording_ids)


def dense(store: Store, question: str, qvec: np.ndarray, k: int = 10, recording_ids=None, **_) -> list[Hit]:
    return store.dense_search(qvec, k, recording_ids)


def hybrid(store: Store, question: str, qvec: np.ndarray, k: int = 10, recording_ids=None, pool: int = 50,
           speakers: dict[str, dict[str, str]] | None = None, own: list[str] | None = None, **_) -> list[Hit]:
    """Dense and BM25. A question that names one of `speakers` (recording -> label -> name) adds hits after the `k` normal ones."""
    scope = recording_ids if own is None else own
    a = store.dense_search(qvec, pool, scope)
    b = store.bm25_search(question, pool, scope)
    hits = rrf([a, b], k, names=["dense", "bm25"])
    return join_speaker(hits, speaker_search(store, question, speakers, recording_ids, pool)) if speakers else hits


METHODS: dict[str, Callable] = {"bm25": bm25, "dense": dense, "hybrid": hybrid}


def search_global(stores: dict[str, Store] | Store, method: str, question: str, qvec, k: int = 10, recording_ids=None) -> list[Hit]:
    """Option A: one store holds all recordings; one global top-k."""
    return METHODS[method](stores, question, qvec, k=k, recording_ids=recording_ids)


def search_per_recording(stores: dict[str, Store], method: str, question: str, qvec, k: int = 10,
                         per_recording_k: int | None = None, merge: str = "score") -> list[Hit]:
    """Option B: one store per recording; top-m of each, then merge.

    merge = "score": sort by the method score (comparable for dense cosine; for BM25 only inside one
            index, so it is a weak choice there);
    merge = "rrf":   rank-based; recordings tie at equal rank (order by score inside a tie).
    """
    m = per_recording_k or k
    per = {rid: METHODS[method](st, question, qvec, k=m) for rid, st in stores.items()}
    if merge == "score":
        allh = [h for hs in per.values() for h in hs]
        allh.sort(key=lambda h: -h.score)
        return allh[:k]
    if merge == "rrf":
        scored = []
        for rid, hs in per.items():
            for rank, h in enumerate(hs, start=1):
                scored.append((1.0 / (RRF_K + rank), h.score, h))
        scored.sort(key=lambda t: (-t[0], -t[1]))
        return [h for _, _, h in scored[:k]]
    raise ValueError(f"unknown merge {merge}")
