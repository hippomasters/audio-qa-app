"""LangChain parts of the question path.

Each part replaced project code only after the A/B test in eval/langchain_ab/ showed identical results at
equal latency (RESULTS.md): prompt template, ChatOllama client, structured output (Pydantic), the SQLite
hybrid search as a retriever, and the reranker as a document compressor. tests/test_lc.py checks each part
against the code it replaced. pipeline.py joins the parts into one LCEL chain.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

from langchain_classic.retrievers import ContextualCompressionRetriever
from langchain_core.callbacks import BaseCallbackHandler, CallbackManagerForRetrieverRun
from langchain_core.documents import BaseDocumentCompressor, Document
from langchain_core.exceptions import OutputParserException
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.retrievers import BaseRetriever
from langchain_ollama import ChatOllama
from pydantic import BaseModel, ConfigDict, Field

from .answer import SYSTEM_PROMPT, LLMResult, build_user_prompt, fmt_time
from .retrieval.rerank import rerank_with
from .retrieval.search import hybrid
from .retrieval.speakers import top_with_speaker
from .verify import verify


class AnswerModel(BaseModel):
    """The answer JSON. Same fields and order as answer.JSON_SCHEMA."""

    answer: str
    citations: list[int]
    answerable: bool


def _literal(text: str) -> str:
    return text.replace("{", "{{").replace("}", "}}")


ANSWER_PROMPT = ChatPromptTemplate.from_messages([
    ("system", _literal(SYSTEM_PROMPT)),
    ("human", "<passages>\n{passages}\n</passages>\n\nQuestion: {question}\n\nReply with the JSON object only."),
])


def prompt_vars(question: str, hits: list, names: dict[str, str] | None = None) -> dict[str, str]:
    names = names or {}
    parts = [f"[{i}] recording: {names.get(h.recording_id, h.recording_id)} | time: {fmt_time(h.start)}-{fmt_time(h.end)}\n{h.text}"
             for i, h in enumerate(hits, start=1)]
    return {"passages": "\n\n".join(parts) if parts else "(no passages)", "question": question}


def fitting_hits(question: str, hits: list, names: dict[str, str] | None, fits: Callable[[list], bool]) -> list:
    """Drop the lowest-ranked passages until `fits(messages)`. The first passage always stays."""
    while len(hits) > 1 and not fits(ANSWER_PROMPT.format_messages(**prompt_vars(question, hits, names))):
        hits = hits[:-1]
    return hits


def parse_with_langchain(text: str) -> dict | None:
    try:
        return PydanticOutputParser(pydantic_object=AnswerModel).parse(text or "").model_dump()
    except OutputParserException:
        return None


def verified_tuple(raw: dict | None, hits: list) -> tuple:
    """What the user sees after the citation check: answer text, answer/refuse, cited chunks."""
    v = verify(raw, hits)
    return v.answer, v.answerable, [c.chunk_id for c in v.citations]


def make_chat(model: str, host: str, num_ctx: int = 8192, max_tokens: int = 512, temperature: float = 0.0,
              keep_alive: str = "30m", fmt: dict | None = None) -> ChatOllama:
    """Same request options as answer.OllamaLLM: thinking off, seed 0."""
    return ChatOllama(model=model, base_url=host, num_ctx=num_ctx, num_predict=max_tokens, temperature=temperature,
                      seed=0, reasoning=False, keep_alive=keep_alive, format=fmt)


class _FirstToken(BaseCallbackHandler):
    def __init__(self) -> None:
        self.t: float | None = None

    def on_llm_new_token(self, token: str, **kwargs: Any) -> None:
        if token and self.t is None:
            self.t = time.perf_counter()


def _result(msg, t0: float, cb: _FirstToken) -> LLMResult:
    usage = getattr(msg, "usage_metadata", None) or {}
    return LLMResult(msg.content, None if cb.t is None else cb.t - t0, time.perf_counter() - t0,
                     usage.get("input_tokens"), usage.get("output_tokens"))


def generate_client(chat: ChatOllama, question: str, hits: list, names: dict[str, str] | None = None):
    """R3: ChatOllama replaces the HTTP client. Same messages, schema (set in make_chat) and parser as answer.py."""
    from .answer import parse_json_output

    cb, t0 = _FirstToken(), time.perf_counter()
    msg = chat.invoke([SystemMessage(SYSTEM_PROMPT), HumanMessage(build_user_prompt(question, hits, names))],
                      config={"callbacks": [cb]})
    return parse_json_output(msg.content), _result(msg, t0, cb)


def structured_chain(chat: ChatOllama):
    return ANSWER_PROMPT | chat.with_structured_output(AnswerModel, method="json_schema", include_raw=True)


def generate_structured(chat: ChatOllama, question: str, hits: list, names: dict[str, str] | None = None):
    """R1 + R4: prompt template, then ChatOllama with Pydantic structured output."""
    cb, t0 = _FirstToken(), time.perf_counter()
    out = structured_chain(chat).invoke(prompt_vars(question, hits, names), config={"callbacks": [cb]})
    parsed = out.get("parsed")
    return (parsed.model_dump() if parsed is not None else None), _result(out["raw"], t0, cb)


def to_doc(hit) -> Document:
    return Document(page_content=hit.text, id=hit.chunk_id,
                    metadata={"hit": hit, "chunk_id": hit.chunk_id, "recording_id": hit.recording_id,
                              "start": hit.start, "end": hit.end})


class TranscriptRetriever(BaseRetriever):
    """R5: the SQLite hybrid search (FTS5 + sqlite-vec, own RRF) as a LangChain retriever."""

    model_config = ConfigDict(arbitrary_types_allowed=True)
    store: Any
    embedder: Any
    pool: int = 20
    recording_ids: list[str] | None = None
    speakers: dict[str, dict[str, str]] | None = None
    timings: dict = Field(default_factory=dict)

    def _get_relevant_documents(self, query: str, *, run_manager: CallbackManagerForRetrieverRun) -> list[Document]:
        t = time.perf_counter()
        qvec = self.embedder.encode_queries([query])[0]
        self.timings["embed"] = time.perf_counter() - t
        t = time.perf_counter()
        hits = hybrid(self.store, query, qvec, k=self.pool, recording_ids=self.recording_ids or None, speakers=self.speakers)
        self.timings["search"] = time.perf_counter() - t
        return [to_doc(h) for h in hits]


class HitReranker(BaseDocumentCompressor):
    """R6: the current reranker (any object with score(question, docs)) as a LangChain document compressor."""

    model_config = ConfigDict(arbitrary_types_allowed=True)
    scorer: Any
    top_k: int = 5
    timings: dict = Field(default_factory=dict)

    def compress_documents(self, documents, query, callbacks=None):
        t = time.perf_counter()
        out = top_with_speaker(rerank_with(self.scorer, query, [d.metadata["hit"] for d in documents]), self.top_k)
        self.timings["rerank"] = time.perf_counter() - t
        return [to_doc(h) for h in out]


class TopK(BaseDocumentCompressor):
    """No reranker: keep the first `top_k` search results."""

    top_k: int = 5
    timings: dict = Field(default_factory=dict)

    def compress_documents(self, documents, query, callbacks=None):
        t = time.perf_counter()
        out = top_with_speaker([d.metadata["hit"] for d in documents], self.top_k)
        self.timings["rerank"] = time.perf_counter() - t
        return [to_doc(h) for h in out]


def retriever(store, embedder, scorer, top_k: int = 5, pool: int = 20,
              recording_ids: list[str] | None = None,
              speakers: dict[str, dict[str, str]] | None = None) -> ContextualCompressionRetriever:
    """Hybrid search for `pool` chunks, then the reranker (or a plain top-k cut) keeps `top_k`.

    A question that names one of `speakers` can get up to `speakers.ADDED` passages more (retrieval/speakers.py).
    """
    base = TranscriptRetriever(store=store, embedder=embedder, pool=pool, recording_ids=recording_ids, speakers=speakers)
    step = HitReranker(scorer=scorer, top_k=top_k) if scorer is not None else TopK(top_k=top_k)
    return ContextualCompressionRetriever(base_compressor=step, base_retriever=base)
