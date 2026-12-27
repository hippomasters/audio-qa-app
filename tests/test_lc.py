"""LangChain versions of the question path must reproduce the current behaviour (eval/langchain_ab/PLAN.md)."""
import json

import pytest
from fake_chat import fake_chat

from audioqa import lc  # noqa: E402
from audioqa.answer import JSON_SCHEMA, SYSTEM_PROMPT, LLMResult, build_user_prompt, generate_answer, parse_json_output  # noqa: E402
from audioqa.pipeline import Pipeline  # noqa: E402
from audioqa.retrieval.chunking import Chunk  # noqa: E402
from audioqa.retrieval.embed import FakeEmbedder  # noqa: E402
from audioqa.retrieval.rerank import rerank_with  # noqa: E402
from audioqa.retrieval.search import hybrid  # noqa: E402
from audioqa.retrieval.store import Hit, Store  # noqa: E402
from audioqa.verify import verify  # noqa: E402

REPLY = {"answer": "They chose {blue}.", "citations": [1], "answerable": True}


def hits():
    return [Hit(1, "r1:0", "r1", 0.0, 12.0, 'A: We chose {blue}. B: "Agreed."', 0.9, [{"speaker": "A", "text": "We chose {blue}.", "start": 0, "end": 5}]),
            Hit(2, "r2:0", "r2", 61.0, 75.0, "C: The battery lasts one day.", 0.5, [{"speaker": "C", "text": "The battery lasts one day.", "start": 61, "end": 75}])]


class Capture:
    def __init__(self, text):
        self.text, self.calls = text, []

    def generate(self, system, user, schema):
        self.calls.append((system, user, schema))
        return LLMResult(self.text, 0.1, 0.2, 11, 7)


def chat_with(text, **kw):
    return fake_chat(text, **kw)


def test_r1_prompt_template_renders_the_current_messages():
    q = "What did they {choose}?"
    msgs = lc.ANSWER_PROMPT.format_messages(**lc.prompt_vars(q, hits(), {"r1": "Meeting one"}))
    assert [m.type for m in msgs] == ["system", "human"]
    assert msgs[0].content == SYSTEM_PROMPT
    assert msgs[1].content == build_user_prompt(q, hits(), {"r1": "Meeting one"})


def test_labelled_prompt_names_the_speaker_of_each_line_for_its_recording():
    two = hits()
    two[0].turns = [{"speaker": "SPEAKER_00", "text": "We chose {blue}.", "start": 0, "end": 5},
                    {"speaker": "SPEAKER_00", "text": "It is cheap.", "start": 5, "end": 8},
                    {"speaker": "SPEAKER_01", "text": "Agreed.", "start": 8, "end": 12}]
    two[1].turns[0]["speaker"] = "SPEAKER_01"
    labels = {"r1": {"SPEAKER_00": "Speaker 1", "SPEAKER_01": "Asha\n Rao"}, "r2": {"SPEAKER_01": "Speaker 2"}}
    msgs = lc.LABELLED_PROMPT.format_messages(**lc.prompt_vars("Why?", two, {"r1": "Talk.wav", "r2": "Talk.wav"}, labels))
    assert msgs[0].content == lc.LABELLED_SYSTEM_PROMPT
    assert ("[1] recording: Talk.wav | time: 0:00-0:12\nSpeaker 1: We chose {blue}. It is cheap.\nAsha Rao: Agreed.\n\n"
            "[2] recording: Talk.wav (2) | time: 1:01-1:15\nSpeaker 2: The battery lasts one day.\n") in msgs[1].content


def test_labelled_prompt_asks_for_a_complete_answer_and_limits_reasons_and_decisions():
    rule = next(line for line in lc.LABELLED_SYSTEM_PROMPT.splitlines() if line.startswith("5. "))
    assert "complete answer" in rule and "reason only if a passage states it" in rule and "do not call it a decision" in rule
    assert "proposed" not in SYSTEM_PROMPT


def test_labelled_request_uses_the_labelled_prompt_and_sets_the_penalty():
    chat, rec = chat_with(json.dumps(REPLY), presence_penalty=0.0)
    raw, _ = lc.generate_structured(chat, "What colour?", hits(), None, {})
    sent = rec.calls[0]
    assert raw == REPLY and sent["messages"][0]["content"] == lc.LABELLED_SYSTEM_PROMPT
    assert "\nA: We chose {blue}." in sent["messages"][1]["content"]
    assert sent["options"] == {"num_ctx": 8192, "num_predict": 512, "temperature": 0.0, "seed": 0, "presence_penalty": 0.0}


def test_a_citation_of_a_left_out_passage_is_dropped():
    st, emb = library()
    chat, rec = chat_with(json.dumps({"answer": "Blue.", "citations": [2, 3], "answerable": True}))
    fits = lambda messages: "[3]" not in messages[1].content  # noqa: E731
    got = Pipeline(st, emb, chat, reranker=Scorer(), top_k=4, pool=6, labels={}, fits=fits).ask("blue remote")
    assert len(got.hits) == 2 and got.dropped_citations == [3]
    assert [c.chunk_id for c in got.citations] == [got.hits[1].chunk_id]
    assert got.hits[1].text in rec.calls[0]["messages"][1]["content"]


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
def test_r5_r6_retriever_returns_the_reference_chunks_in_order(scope):
    """Reference = the code before LangChain: hybrid search, then the reranker on the pool."""
    st, emb = library()
    want = rerank_with(Scorer(), "blue remote", hybrid(st, "blue remote", emb.encode_queries(["blue remote"])[0], k=4, recording_ids=scope), 2)
    got = lc.retriever(st, emb, Scorer(), top_k=2, pool=4, recording_ids=scope).invoke("blue remote")
    assert [d.metadata["hit"] for d in got] == want


def test_retriever_without_reranker_keeps_the_search_order():
    st, emb = library()
    want = hybrid(st, "blue remote", emb.encode_queries(["blue remote"])[0], k=4)[:2]
    assert [d.metadata["hit"] for d in lc.retriever(st, emb, None, top_k=2, pool=4).invoke("blue remote")] == want


def test_r12_pipeline_matches_the_code_before_langchain():
    st, emb = library()
    text = json.dumps({"answer": "Blue.", "citations": [1], "answerable": True})
    ref_hits = rerank_with(Scorer(), "blue remote", hybrid(st, "blue remote", emb.encode_queries(["blue remote"])[0], k=4, recording_ids=["r1"]), 2)
    raw, _ = generate_answer(Capture(text), "blue remote", ref_hits)
    want = verify(raw, ref_hits, None, ref_hits[0].score)
    chat, _ = chat_with(text)
    got = Pipeline(st, emb, chat, reranker=Scorer(), top_k=2, pool=4).ask("blue remote", ["r1"])
    assert (got.answer, got.answerable, [c.chunk_id for c in got.citations], got.refusal_reason) == \
           (want.answer, want.answerable, [c.chunk_id for c in want.citations], want.refusal_reason)
    assert [h.chunk_id for h in got.hits] == [h.chunk_id for h in ref_hits]


PEOPLE = {"r1": {"A": "Anna"}, "r2": {"A": "Tom"}}
PERSON_QUESTION = "What did Anna say about {blue}?"
REFUSAL = {"answer": "", "citations": [], "answerable": False}


def test_person_first_without_a_name_keeps_hits_and_request():
    st, emb = library()
    chat, rec = chat_with(json.dumps(REPLY))
    normal = Pipeline(st, emb, chat, labels=PEOPLE, person_first=False).ask("blue remote")
    first = Pipeline(st, emb, chat, labels=PEOPLE, person_first=True).ask("blue remote")
    assert normal.hits == first.hits
    assert len(rec.calls) == 2 and rec.calls[0] == rec.calls[1]


@pytest.mark.parametrize("scope", [None, [], ["r2", "r1"]])
def test_person_first_answer_sends_one_request_without_a_note(scope):
    st, emb = library()
    chat, rec = chat_with(json.dumps(REPLY))
    got = Pipeline(st, emb, chat, labels=PEOPLE, person_note=False).ask(PERSON_QUESTION, scope)
    assert got.answerable and len(rec.calls) == 1
    assert {h.recording_id for h in got.hits} == {"r1"}
    assert rec.calls[0]["messages"][1]["content"].endswith(f"Question: {PERSON_QUESTION}\n\nReply with the JSON object only.")


@pytest.mark.parametrize("second", [REPLY, REFUSAL])
def test_person_first_refusal_retries_normal_search_and_sums_timings(monkeypatch, second):
    st, emb = library()
    chat, rec = chat_with(json.dumps(REFUSAL))
    pipe = Pipeline(st, emb, chat, labels=PEOPLE, person_note=False)
    normal = pipe.retrieve(PERSON_QUESTION, None, {})
    attempt = pipe._attempt
    timings = []

    def respond(*args, **kwargs):
        answer = attempt(*args, **kwargs)
        timings.append(answer.timings.copy())
        rec.text = json.dumps(second)
        return answer

    monkeypatch.setattr(pipe, "_attempt", respond)
    got = pipe.ask(PERSON_QUESTION)
    assert len(rec.calls) == 2
    assert "recording: r2" not in rec.calls[0]["messages"][1]["content"]
    expected = lc.LABELLED_PROMPT.format_messages(**lc.prompt_vars(PERSON_QUESTION, normal, labels=PEOPLE))
    assert rec.calls[1]["messages"][1]["content"] == expected[1].content
    assert got.answerable == second["answerable"]
    if got.answerable:
        assert got.hits == normal and got.raw == REPLY
    else:
        assert {h.recording_id for h in got.hits} == {"r1"}
    stages = ("embed", "search", "rerank", "generate", "verify")
    for stage in stages:
        assert got.timings[stage] == timings[0][stage] + timings[1][stage]
    assert got.timings["ttft"] == timings[1 if got.answerable else 0]["ttft"]
    assert got.timings["total"] >= sum(got.timings[k] for k in stages)


def test_person_first_no_hits_returns_second_try_even_on_refusal(monkeypatch):
    st, emb = library()
    st.add_recording("empty", "empty")
    chat, rec = chat_with(json.dumps(REFUSAL))
    pipe = Pipeline(st, emb, chat, labels={"empty": {"A": "Anna"}})
    retrieve = pipe.retrieve
    attempts = []

    def record(*args, **kwargs):
        attempts.append(retrieve(*args, **kwargs))
        return attempts[-1]

    monkeypatch.setattr(pipe, "retrieve", record)
    got = pipe.ask(PERSON_QUESTION)
    assert attempts == [[], got.hits]
    assert len(rec.calls) == 1 and got.hits and got.raw == REFUSAL


@pytest.mark.parametrize(("scope", "note"), [
    (["r1"], '\n\nOnly the lines that start with "Anna:" are the words of Anna. Do not say that Anna said what another person said.'),
    (None, '\n\nOnly the lines that start with "Anna:" or "Tom:" are the words of Anna or Tom. '
           'Do not say that Anna or Tom said what another person said.'),
])
def test_person_note_is_in_the_request_and_the_size_check(scope, note):
    st, emb = library()
    chat, rec = chat_with(json.dumps(REPLY))
    question = "Did Tom and Anna choose {blue}?"
    checked = []

    def fits(messages):
        checked.append(messages[1].content)
        return note not in messages[1].content or "[3]" not in messages[1].content

    got = Pipeline(st, emb, chat, labels=PEOPLE, fits=fits).ask(question, scope)
    sent = rec.calls[0]["messages"][1]["content"]
    assert len(got.hits) == 2 and checked[-1] == sent
    assert sent.endswith(f"Question: {question}{note}\n\nReply with the JSON object only.")


def test_person_note_ignores_names_outside_scope():
    st, emb = library()
    chat, rec = chat_with(json.dumps(REPLY))
    Pipeline(st, emb, chat, labels=PEOPLE).ask(PERSON_QUESTION, ["r2"])
    assert rec.calls[0]["messages"][1]["content"].endswith(f"Question: {PERSON_QUESTION}\n\nReply with the JSON object only.")
