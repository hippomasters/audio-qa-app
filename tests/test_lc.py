"""LangChain versions of the question path must reproduce the current behaviour (eval/langchain_ab/PLAN.md)."""
import json

import pytest

pytest.importorskip("langchain_core")
pytest.importorskip("langchain_ollama")

from audioqa import lc  # noqa: E402
from audioqa.answer import JSON_SCHEMA, SYSTEM_PROMPT, LLMResult, build_user_prompt, generate_answer, parse_json_output  # noqa: E402
from audioqa.pipeline import Pipeline  # noqa: E402
from audioqa.retrieval.chunking import Chunk  # noqa: E402
from audioqa.retrieval.embed import FakeEmbedder  # noqa: E402
from audioqa.retrieval.store import Hit, Store  # noqa: E402
from audioqa.verify import verify  # noqa: E402

REPLY = {"answer": "They chose {blue}.", "citations": [1], "answerable": True}


def hits():
    return [Hit(1, "r1:0", "r1", 0.0, 12.0, 'A: We chose {blue}. B: "Agreed."', 0.9, [{"speaker": "A", "text": "We chose {blue}.", "start": 0, "end": 5}]),
            Hit(2, "r2:0", "r2", 61.0, 75.0, "C: The battery lasts one day.", 0.5, [{"speaker": "C", "text": "The battery lasts one day.", "start": 61, "end": 75}])]


class Recorder:
    """Stands in for the ollama client inside ChatOllama and records the request."""

    def __init__(self, text):
        self.text, self.calls = text, []

    def chat(self, **kw):
        self.calls.append(kw)
        yield {"model": kw["model"], "message": {"role": "assistant", "content": self.text[:5]}, "done": False}
        yield {"model": kw["model"], "message": {"role": "assistant", "content": self.text[5:]}, "done": False}
        yield {"model": kw["model"], "message": {"role": "assistant", "content": ""}, "done": True, "done_reason": "stop",
               "prompt_eval_count": 11, "eval_count": 7}


class Capture:
    def __init__(self, text):
        self.text, self.calls = text, []

    def generate(self, system, user, schema):
        self.calls.append((system, user, schema))
        return LLMResult(self.text, 0.1, 0.2, 11, 7)


def chat_with(text, **kw):
    chat = lc.make_chat("qwen3.5:9b", "http://127.0.0.1:1", **kw)
    rec = Recorder(text)
    object.__setattr__(chat, "_client", rec)
    return chat, rec


def test_r1_prompt_template_renders_the_current_messages():
    q = "What did they {choose}?"
    msgs = lc.ANSWER_PROMPT.format_messages(**lc.prompt_vars(q, hits(), {"r1": "Meeting one"}))
    assert [m.type for m in msgs] == ["system", "human"]
    assert msgs[0].content == SYSTEM_PROMPT
    assert msgs[1].content == build_user_prompt(q, hits(), {"r1": "Meeting one"})


def test_r1_prompt_template_handles_no_passages():
    msgs = lc.ANSWER_PROMPT.format_messages(**lc.prompt_vars("Why?", []))
    assert msgs[1].content == build_user_prompt("Why?", [])


@pytest.mark.parametrize("text", [json.dumps(REPLY), "```json\n" + json.dumps(REPLY) + "\n```", "not json",
                                  json.dumps({**REPLY, "citations": ["1"]}), json.dumps({"answer": "x"}), ""])
def test_r2_parser_gives_the_same_checked_result(text):
    assert lc.verified_tuple(lc.parse_with_langchain(text), hits()) == lc.verified_tuple(parse_json_output(text), hits())


@pytest.mark.parametrize("arm", ["client", "structured"])
def test_r3_r4_send_the_same_request_and_return_the_same_answer(arm):
    text = json.dumps(REPLY)
    base = Capture(text)
    raw0, _ = generate_answer(base, "What colour?", hits())
    chat, rec = chat_with(text, fmt=JSON_SCHEMA if arm == "client" else None)
    fn = lc.generate_client if arm == "client" else lc.generate_structured
    raw, res = fn(chat, "What colour?", hits())
    sent = rec.calls[0]
    assert [(m["role"], m["content"]) for m in sent["messages"]] == [("system", base.calls[0][0]), ("user", base.calls[0][1])]
    assert sent["options"] == {"num_ctx": 8192, "num_predict": 512, "temperature": 0.0, "seed": 0}
    assert sent["think"] is False and sent["keep_alive"] == "30m" and sent["stream"] is True
    if arm == "client":
        assert sent["format"] == JSON_SCHEMA
    else:
        assert set(sent["format"]["properties"]) == set(JSON_SCHEMA["properties"])
        assert set(sent["format"]["required"]) == set(JSON_SCHEMA["required"])
    assert raw == raw0
    assert res.ttft_s is not None and res.total_s >= res.ttft_s
    assert (res.prompt_tokens, res.output_tokens) == (11, 7)


def test_r4_invalid_reply_becomes_none_like_the_current_parser():
    chat, _ = chat_with("not json")
    raw, _ = lc.generate_structured(chat, "Q?", hits())
    assert raw is None and verify(raw, hits()).refusal_reason == "invalid_output"


class Scorer:
    def score(self, q, docs):
        return [len(d) % 7 / 7 for d in docs]


def library():
    st, emb = Store(":memory:", 64), FakeEmbedder(64)
    texts = {"r1": ["the remote is blue and round", "we chose a yellow case", "battery lasts a year"],
             "r2": ["blue buttons on the remote", "the price is twelve euros", "voice control was dropped"]}
    for rid, tx in texts.items():
        st.add_recording(rid, rid)
        ch = [Chunk(rid, i, i * 10.0, i * 10.0 + 9, t, [{"speaker": "A", "text": t, "start": i * 10.0, "end": i * 10.0 + 9}])
              for i, t in enumerate(tx)]
        st.add_chunks(ch, emb.encode_documents([c.text for c in ch]))
    return st, emb


@pytest.mark.parametrize("scope", [None, ["r1"], ["r2", "r1"]])
def test_r5_r6_retriever_returns_the_pipeline_chunks_in_order(scope):
    st, emb = library()
    pipe = Pipeline(st, emb, llm=None, reranker=Scorer(), top_k=2, pool=4)
    want = pipe.retrieve("blue remote", scope, {})
    got = lc.retriever(st, emb, Scorer(), top_k=2, pool=4, recording_ids=scope).invoke("blue remote")
    assert [d.metadata["hit"] for d in got] == want


def test_r12_chain_matches_pipeline_ask():
    st, emb = library()
    text = json.dumps({"answer": "Blue.", "citations": [1], "answerable": True})
    pipe = Pipeline(st, emb, Capture(text), reranker=Scorer(), top_k=2, pool=4)
    want = pipe.ask("blue remote", ["r1"])
    chat, _ = chat_with(text)
    got = lc.ask(st, emb, Scorer(), chat, "blue remote", ["r1"], top_k=2, pool=4)
    assert (got.answer, got.answerable, [c.chunk_id for c in got.citations], got.refusal_reason) == \
           (want.answer, want.answerable, [c.chunk_id for c in want.citations], want.refusal_reason)
    assert [h.chunk_id for h in got.hits] == [h.chunk_id for h in want.hits]
