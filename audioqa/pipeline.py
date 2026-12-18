"""Question -> retrieval -> answer -> citation check -> refusal.

Retrieval follows docs/DECISIONS_V2.md: hybrid FTS5 + sqlite-vec with RRF, then the reranker on the top 20.
Embedder, reranker and LLM are passed in, so tests can use fakes.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

from .answer import generate_answer
from .retrieval.rerank import rerank_with
from .retrieval.search import hybrid
from .retrieval.store import Store
from .verify import REFUSAL_TEXT, Citation, verify


@dataclass
class Answer:
    question: str
    answer: str
    answerable: bool
    citations: list[Citation]
    refusal_reason: str | None
    timings: dict[str, float]            # seconds per stage: embed, search, rerank, generate, verify, total; ttft
    hits: list = field(default_factory=list)       # the chunks that were in the prompt, in order
    raw: dict | None = None                        # parsed model output before the check
    dropped_citations: list = field(default_factory=list)
    prompt_tokens: int | None = None
    output_tokens: int | None = None


class Pipeline:
    def __init__(self, store: Store, embedder, llm, reranker=None, top_k: int = 5, pool: int = 20, rerank_floor: float | None = None,
                 names: dict[str, str] | None = None):
        self.store, self.embedder, self.llm, self.reranker = store, embedder, llm, reranker
        self.top_k, self.pool, self.rerank_floor = top_k, pool, rerank_floor
        self.names = names or {}

    def retrieve(self, question: str, recording_ids: list[str] | None, timings: dict[str, float]) -> list:
        t = time.perf_counter()
        qvec = self.embedder.encode_queries([question])[0]
        timings["embed"] = time.perf_counter() - t
        t = time.perf_counter()
        hits = hybrid(self.store, question, qvec, k=self.pool, recording_ids=recording_ids)
        timings["search"] = time.perf_counter() - t
        t = time.perf_counter()
        if self.reranker is not None and hits:
            hits = rerank_with(self.reranker, question, hits, self.top_k)
        else:
            hits = hits[: self.top_k]
        timings["rerank"] = time.perf_counter() - t
        return hits

    def ask(self, question: str, recording_ids: list[str] | None = None) -> Answer:
        """Answer one question. ``recording_ids`` limits the search; None or empty searches all recordings."""
        t0 = time.perf_counter()
        timings: dict[str, float] = {}
        hits = self.retrieve(question, recording_ids or None, timings)
        if not hits:
            timings["total"] = time.perf_counter() - t0
            return Answer(question, REFUSAL_TEXT, False, [], "no_evidence", timings)
        raw, res = generate_answer(self.llm, question, hits, self.names)
        timings["generate"] = res.total_s
        if res.ttft_s is not None:
            timings["ttft"] = res.ttft_s
        t = time.perf_counter()
        top = hits[0].score if self.reranker is not None else None
        v = verify(raw, hits, self.rerank_floor, top)
        timings["verify"] = time.perf_counter() - t
        timings["total"] = time.perf_counter() - t0
        return Answer(question, v.answer, v.answerable, v.citations, v.refusal_reason, timings, hits, raw, v.dropped,
                      res.prompt_tokens, res.output_tokens)
