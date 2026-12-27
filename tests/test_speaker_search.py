import pytest

from audioqa import lc
from audioqa.pipeline import Pipeline
from audioqa.retrieval import Chunk, Store
from audioqa.retrieval.embed import FakeEmbedder
from audioqa.retrieval.search import hybrid
from audioqa.retrieval.speakers import ADDED, named_speakers, person_recordings, speaker_search, top_with_speaker

NAMES = {"r1": {"S0": "Anna Berg", "S1": "Will"}, "r2": {"S0": "Tom"}}


@pytest.mark.parametrize(("question", "found"), [
    ("What did Anna say about the price?", {"r1": {"S0"}}),
    ("what did anna berg say?", {"r1": {"S0"}}),
    ("What did ANNA BERG'S team want?", {"r1": {"S0"}}),
    ("what did tom say?", {"r2": {"S0"}}),
    ("Did Tom and Anna agree?", {"r1": {"S0"}, "r2": {"S0"}}),
    ("Why did Will refuse?", {"r1": {"S1"}}),
    ("Will the price change?", {}),
    ("When will tomorrow's meeting start?", {}),
    ("What is the price?", {}),
    ("What did they tell Anna?", {"r1": {"S0"}}),
])
def test_names_in_the_question(question, found):
    assert named_speakers(question, NAMES)[0] == found


def test_a_part_of_a_name_does_not_match_inside_another_name():
    roles = {"r": {"A": "Industrial Designer", "B": "User Interface Designer", "C": "Project Manager"}}
    assert named_speakers("What did the Industrial Designer want?", roles)[0] == {"r": {"A"}}
    assert named_speakers("why did the project manager's plan fail?", roles)[0] == {"r": {"C"}}
    assert named_speakers("What is the project about?", roles)[0] == {}
    numbered = {"r": {"A": "Speaker 1", "B": "Speaker 2", "C": "Speaker 12"}}
    assert named_speakers("What did Speaker 2 say?", numbered) == ({"r": {"B"}}, "What did   say?")


def store(*passages):
    st, emb = Store(":memory:", 64), FakeEmbedder(64)
    for rid in dict.fromkeys(p[0] for p in passages):
        st.add_recording(rid, rid)
    for i, (rid, turns) in enumerate(passages):
        turns = [{"speaker": s, "text": t, "start": 10.0 * i + n, "end": 10.0 * i + n + 1} for n, (s, t) in enumerate(turns)]
        chunk = Chunk(rid, i, 10.0 * i, 10.0 * i + 9, " ".join(t["text"] for t in turns), turns)
        st.add_chunks([chunk], emb.encode_documents([chunk.text]))
    return st, emb


PASSAGES = [
    ("r2", [("S0", "The price, the price, what a price."), ("S1", "Lunch is ready.")]),
    ("r1", [("S1", "The price is fine, a good price."), ("S0", "Lunch is ready.")]),
    ("r1", [("S1", "Hello all of you, good morning."), ("S0", "I find the price too high for students.")]),
]
ANNA = {"r1": {"S0": "Anna"}}
QUESTION = "What did Anna say about the price?"


def test_only_the_words_of_the_named_person_count():
    st, _ = store(*PASSAGES)
    assert [h.chunk_id for h in speaker_search(st, QUESTION, ANNA)] == ["r1#00002"]
    assert speaker_search(st, "What did they say about the price?", ANNA) == []
    assert speaker_search(st, "Anna?", ANNA) == []


@pytest.mark.parametrize(("names", "scope"), [
    (ANNA, ["r1"]), (ANNA, ["r2"]), ({"r1": {"S0": "Anna"}, "r2": {"S0": "Anna"}}, None), ({}, None), (None, None)])
def test_a_name_that_does_not_tell_the_recordings_apart_changes_nothing(names, scope):
    st, emb = store(*PASSAGES)
    vec = emb.encode_queries([QUESTION])[0]
    assert speaker_search(st, QUESTION, names, scope) == []
    assert hybrid(st, QUESTION, vec, recording_ids=scope, speakers=names) == hybrid(st, QUESTION, vec, recording_ids=scope)


class CountsPrices:
    def score(self, question, docs):
        return [d.lower().count("price") / 10 for d in docs]


@pytest.mark.parametrize("scorer", [None, CountsPrices()])
@pytest.mark.parametrize("scope", [None, ["r1", "r2"]])
def test_passage_of_the_named_person_follows_the_normal_ones(scorer, scope):
    st, emb = store(*PASSAGES)
    without = lc.retriever(st, emb, scorer, top_k=1, recording_ids=scope).invoke(QUESTION)
    named = lc.retriever(st, emb, scorer, top_k=1, recording_ids=scope, speakers=ANNA).invoke(QUESTION)
    assert [d.metadata["chunk_id"] for d in without] == ["r2#00000"]
    assert [d.metadata["chunk_id"] for d in named] == ["r2#00000", "r1#00002"]


class PrefersAnna:
    def score(self, question, docs):
        return [float("cheap" in d) for d in docs]


@pytest.mark.parametrize("scorer", [None, CountsPrices(), PrefersAnna()])
@pytest.mark.parametrize("pool", [3, 5, 12])
def test_a_wrong_person_never_pushes_out_a_normal_passage(scorer, pool):
    st, emb = store(*[("r2", [("S0", f"The price, topic {i}.")]) for i in range(6)],
                    *[("r1", [("S1", "Hello all of you, good morning, sit down please."), ("S0", f"A cheap price {i}.")]) for i in range(6)])
    without = lc.retriever(st, emb, scorer, top_k=3, pool=pool).invoke(QUESTION)
    named = lc.retriever(st, emb, scorer, top_k=3, pool=pool, speakers=ANNA).invoke(QUESTION)
    ids, base = ([d.metadata["chunk_id"] for d in docs] for docs in (named, without))
    assert ids[:3] == base and len(set(ids)) == 3 + ADDED
    assert all(i.startswith("r1") for i in ids[3:])


def test_order_and_scores_stay_without_a_name():
    st, emb = store(*PASSAGES)
    hits = hybrid(st, "What is the price?", emb.encode_queries(["What is the price?"])[0], speakers=ANNA)
    assert top_with_speaker(hits, 2) == hits[:2] and all("speaker" not in h.scores for h in hits)


def test_a_default_label_starts_no_search():
    st, emb = store(*PASSAGES)
    question = "What did Speaker 2 say about the price?"
    hits = Pipeline(st, emb, None, top_k=1, labels={"r1": {"S0": "Speaker 2"}}).retrieve(question, None, {})
    assert len(hits) == 1
    assert len(Pipeline(st, emb, None, top_k=1, labels=ANNA).retrieve(QUESTION, None, {})) == 2


@pytest.mark.parametrize(("question", "scope", "expected"), [
    ("Tom and Anna?", ["r3", "r2", "r1"], ["r1", "r2"]),
    ("What is the price?", ["r1", "r2"], []),
    ("Tom and Anna?", ["r1", "r2"], []),
    (QUESTION, ["r2", "r3"], []),
])
def test_person_recordings(question, scope, expected):
    assert person_recordings(question, NAMES, scope) == expected


def test_own_limits_normal_passages_but_not_speaker_search():
    st, emb = store(*PASSAGES)
    vec = emb.encode_queries([QUESTION])[0]
    hits = hybrid(st, QUESTION, vec, recording_ids=["r1", "r2"], speakers=ANNA, own=["r2"])
    assert [h.chunk_id for h in hits] == ["r2#00000", "r1#00002"]
    assert set(hits[0].scores) == {"dense", "bm25"}
    assert hits[1].scores["added"] == 1.0
