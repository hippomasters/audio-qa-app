"""Question -> retrieval -> answer -> citation check -> refusal, as one LangChain (LCEL) chain.

Retrieval follows docs/DECISIONS_V2.md: hybrid FTS5 + sqlite-vec with RRF, then the reranker on the top 20.
The LangChain parts are in lc.py (tested against the code they replaced: eval/langchain_ab/RESULTS.md).
Embedder, reranker and chat model are passed in, so tests can use fakes.
"""

from __future__ import annotations

import logging
import re
import time
from collections.abc import Callable
from dataclasses import dataclass, field

from langchain_core.runnables import RunnableLambda

from . import lc
from .verify import REFUSAL_TEXT, Citation, check_answer

log = logging.getLogger(__name__)
NOT_A_NAME = re.compile(r"Speaker \d+", re.IGNORECASE)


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
    def __init__(self, store, embedder, llm, reranker=None, top_k: int = 5, pool: int = 20, rerank_floor: float | None = None,
                 names: dict[str, str] | None = None, labels: lc.Labels | None = None, fits: Callable[[list], bool] | None = None):
        """`llm` is a LangChain chat model, normally `lc.make_chat(...)` (ChatOllama).

        `fits(messages)` says if a prompt is short enough. The last passages are left out until it is.
        `labels` (recording id -> speaker id -> name) puts a speaker label on each line of the passages. The search uses the names,
        but not a label such as "Speaker 2".
        """
        self.store, self.embedder, self.llm, self.reranker = store, embedder, llm, reranker
        self.top_k, self.pool, self.rerank_floor = top_k, pool, rerank_floor
        self.names, self.labels, self.fits = names or {}, labels, fits
        self.people = {rid: {s: n for s, n in named.items() if not NOT_A_NAME.fullmatch(n.strip())} for rid, named in (labels or {}).items()}

    def retrieve(self, question: str, recording_ids: list[str] | None, timings: dict[str, float]) -> list:
        ret = lc.retriever(self.store, self.embedder, self.reranker, self.top_k, self.pool, recording_ids or None, self.people)
        docs = ret.invoke(question)
        timings.update({"embed": 0.0, "search": 0.0, "rerank": 0.0}, **ret.base_retriever.timings, **ret.base_compressor.timings)
        return [d.metadata["hit"] for d in docs]

    def _chain(self, timings: dict[str, float]):
        def retrieve_step(x):
            return {**x, "hits": self.retrieve(x["question"], x["recording_ids"], timings)}

        def answer_step(x):
            if not x["hits"]:
                return {**x, "raw": None, "res": None}
            hits = x["hits"]
            if self.fits:
                hits = lc.fitting_hits(x["question"], hits, self.names, self.labels, self.fits)
                if len(hits) < len(x["hits"]):
                    log.info("the prompt has room for %d of %d passages", len(hits), len(x["hits"]))
            raw, res = lc.generate_structured(self.llm, x["question"], hits, self.names, self.labels)
            return {**x, "hits": hits, "raw": raw, "res": res}

        # Plain sequence steps: a parallel LCEL step would run the search in another thread, and the
        # SQLite connection may only be used in the thread that opened it.
        return RunnableLambda(retrieve_step) | RunnableLambda(answer_step)

    def ask(self, question: str, recording_ids: list[str] | None = None) -> Answer:
        """Answer one question. ``recording_ids`` limits the search; None or empty searches all recordings."""
        t0 = time.perf_counter()
        timings: dict[str, float] = {}
        out = self._chain(timings).invoke({"question": question, "recording_ids": recording_ids})
        hits, res = out["hits"], out["res"]
        if not hits:
            timings["total"] = time.perf_counter() - t0
            return Answer(question, REFUSAL_TEXT, False, [], "no_evidence", timings)
        timings["generate"] = res.total_s
        if res.ttft_s is not None:
            timings["ttft"] = res.ttft_s
        t = time.perf_counter()
        top = hits[0].score if self.reranker is not None else None
        v = check_answer(out["raw"], hits, self.rerank_floor, top)
        timings["verify"] = time.perf_counter() - t
        timings["total"] = time.perf_counter() - t0
        return Answer(question, v.answer, v.answerable, v.citations, v.refusal_reason, timings, hits, out["raw"], v.dropped,
                      res.prompt_tokens, res.output_tokens)
