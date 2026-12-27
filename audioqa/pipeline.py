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
from .retrieval.speakers import named_speakers, person_recordings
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
                 names: dict[str, str] | None = None, labels: lc.Labels | None = None, fits: Callable[[list], bool] | None = None,
                 person_first: bool = True, person_note: bool = False):
        """`llm` is a LangChain chat model, normally `lc.make_chat(...)` (ChatOllama).

        `fits(messages)` says if a prompt is short enough. The last passages are left out until it is.
        `labels` (recording id -> speaker id -> name) puts a speaker label on each line of the passages. The search uses the names,
        but not a label such as "Speaker 2".
        """
        self.store, self.embedder, self.llm, self.reranker = store, embedder, llm, reranker
        self.top_k, self.pool, self.rerank_floor = top_k, pool, rerank_floor
        self.names, self.labels, self.fits = names or {}, labels, fits
        self.person_first, self.person_note = person_first, person_note
        self.people = {rid: {s: n for s, n in named.items() if not NOT_A_NAME.fullmatch(n.strip())} for rid, named in (labels or {}).items()}

    def retrieve(self, question: str, recording_ids: list[str] | None, timings: dict[str, float],
                 own: list[str] | None = None) -> list:
        ret = lc.retriever(self.store, self.embedder, self.reranker, self.top_k, self.pool, recording_ids or None, self.people, own=own)
        docs = ret.invoke(question)
        timings.update({"embed": 0.0, "search": 0.0, "rerank": 0.0}, **ret.base_retriever.timings, **ret.base_compressor.timings)
        return [d.metadata["hit"] for d in docs]

    def _chain(self, timings: dict[str, float]):
        def retrieve_step(x):
            return {**x, "hits": self.retrieve(x["question"], x["recording_ids"], timings, own=x["own"])}

        def answer_step(x):
            if not x["hits"]:
                return {**x, "raw": None, "res": None}
            hits = x["hits"]
            if self.fits:
                hits = lc.fitting_hits(x["question"], hits, self.names, self.labels, self.fits, note=x["note"])
                if len(hits) < len(x["hits"]):
                    log.info("the prompt has room for %d of %d passages", len(hits), len(x["hits"]))
            raw, res = lc.generate_structured(self.llm, x["question"], hits, self.names, self.labels, note=x["note"])
            return {**x, "hits": hits, "raw": raw, "res": res}

        # Plain sequence steps: a parallel LCEL step would run the search in another thread, and the
        # SQLite connection may only be used in the thread that opened it.
        return RunnableLambda(retrieve_step) | RunnableLambda(answer_step)

    def _person_note(self, question: str, searched: set[str]) -> str:
        found, _ = named_speakers(question, self.people)
        names = sorted({" ".join(self.people[rid][label].split()) for rid in searched.intersection(found) for label in found[rid]})
        if not names:
            return ""
        starts = " or ".join(f'"{name}:"' for name in names)
        people = " or ".join(names)
        return (f"\n\nOnly the lines that start with {starts} are the words of {people}. "
                f"Do not say that {people} said what another person said.")

    def ask(self, question: str, recording_ids: list[str] | None = None) -> Answer:
        """Answer one question. ``recording_ids`` limits the search; None or empty searches all recordings."""
        t0 = time.perf_counter()
        own, note = [], ""
        if self.people and (self.person_first or self.person_note):
            searched = set(recording_ids) if recording_ids else {rid for (rid,) in self.store.db.execute("SELECT id FROM recordings")}
            if self.person_first:
                own = person_recordings(question, self.people, searched)
            if self.person_note:
                note = self._person_note(question, searched)
        answer = self._attempt(question, recording_ids, own or None, note)
        if own and (not answer.answerable or not answer.hits):
            other = self._attempt(question, recording_ids, None, note)
            if other.answerable or not answer.hits:
                answer, other = other, answer
            for key, value in other.timings.items():
                if key != "ttft":
                    answer.timings[key] = answer.timings.get(key, 0.0) + value
        answer.timings["total"] = time.perf_counter() - t0
        return answer

    def _attempt(self, question: str, recording_ids: list[str] | None, own: list[str] | None, note: str) -> Answer:
        timings: dict[str, float] = {}
        out = self._chain(timings).invoke({"question": question, "recording_ids": recording_ids, "own": own, "note": note})
        hits, res = out["hits"], out["res"]
        if not hits:
            return Answer(question, REFUSAL_TEXT, False, [], "no_evidence", timings)
        timings["generate"] = res.total_s
        if res.ttft_s is not None:
            timings["ttft"] = res.ttft_s
        t = time.perf_counter()
        top = hits[0].score if self.reranker is not None else None
        v = check_answer(out["raw"], hits, self.rerank_floor, top)
        timings["verify"] = time.perf_counter() - t
        return Answer(question, v.answer, v.answerable, v.citations, v.refusal_reason, timings, hits, out["raw"], v.dropped,
                      res.prompt_tokens, res.output_tokens)
