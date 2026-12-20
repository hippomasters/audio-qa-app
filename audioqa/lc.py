"""LangChain versions of the question path, for the A/B test in eval/langchain_ab/PLAN.md.

Each function here must reproduce the current code (answer.py, pipeline.py, retrieval/) exactly;
tests/test_lc.py checks this. The app uses a part only after the A/B test shows equal or better results.
"""

from __future__ import annotations

import time
from typing import Any

from langchain_classic.retrievers import ContextualCompressionRetriever
from langchain_core.callbacks import BaseCallbackHandler, CallbackManagerForRetrieverRun
from langchain_core.documents import BaseDocumentCompressor, Document
from langchain_core.exceptions import OutputParserException
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.retrievers import BaseRetriever
from langchain_core.runnables import RunnableLambda
from langchain_ollama import ChatOllama
from pydantic import BaseModel, ConfigDict, Field

from .answer import SYSTEM_PROMPT, LLMResult, build_user_prompt, fmt_time
from .pipeline import Answer
from .retrieval.rerank import rerank_with
from .retrieval.search import hybrid
from .verify import REFUSAL_TEXT, verify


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
    timings: dict = Field(default_factory=dict)

    def _get_relevant_documents(self, query: str, *, run_manager: CallbackManagerForRetrieverRun) -> list[Document]:
        t = time.perf_counter()
        qvec = self.embedder.encode_queries([query])[0]
        self.timings["embed"] = time.perf_counter() - t
        t = time.perf_counter()
        hits = hybrid(self.store, query, qvec, k=self.pool, recording_ids=self.recording_ids or None)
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
        out = rerank_with(self.scorer, query, [d.metadata["hit"] for d in documents], self.top_k)
        self.timings["rerank"] = time.perf_counter() - t
        return [to_doc(h) for h in out]


def retriever(store, embedder, scorer, top_k: int = 5, pool: int = 20, recording_ids: list[str] | None = None):
    base = TranscriptRetriever(store=store, embedder=embedder, pool=pool, recording_ids=recording_ids)
    if scorer is None:
        return base | RunnableLambda(lambda docs: docs[:top_k])
    return ContextualCompressionRetriever(base_compressor=HitReranker(scorer=scorer, top_k=top_k), base_retriever=base)


def ask(store, embedder, scorer, chat: ChatOllama, question: str, recording_ids: list[str] | None = None, top_k: int = 5,
        pool: int = 20, names: dict[str, str] | None = None, rerank_floor: float | None = None) -> Answer:
    """R12: the full question flow as one LCEL chain. Same result as Pipeline.ask."""
    t0 = time.perf_counter()
    gen = structured_chain(chat)

    def answer_step(x):
        hits = [d.metadata["hit"] for d in x["docs"]]
        if not hits:
            return {"hits": [], "raw": None, "msg": None}
        out = gen.invoke(prompt_vars(x["question"], hits, names))
        parsed = out.get("parsed")
        return {"hits": hits, "raw": parsed.model_dump() if parsed is not None else None, "msg": out["raw"]}

    # Retrieval runs as a plain sequence step: RunnablePassthrough.assign would run it in a worker thread,
    # and the SQLite connection may only be used in the thread that opened it.
    ret = retriever(store, embedder, scorer, top_k, pool, recording_ids)
    chain = (RunnableLambda(lambda x: {**x, "docs": ret.invoke(x["question"])})
             | RunnableLambda(answer_step))
    res = chain.invoke({"question": question})
    timings = {"total": time.perf_counter() - t0}
    hits = res["hits"]
    if not hits:
        return Answer(question, REFUSAL_TEXT, False, [], "no_evidence", timings)
    top = hits[0].score if scorer is not None else None
    v = verify(res["raw"], hits, rerank_floor, top)
    usage = getattr(res["msg"], "usage_metadata", None) or {}
    return Answer(question, v.answer, v.answerable, v.citations, v.refusal_reason, timings, hits, res["raw"], v.dropped,
                  usage.get("input_tokens"), usage.get("output_tokens"))
