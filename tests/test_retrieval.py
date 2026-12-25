import pytest

pytest.importorskip("sqlite_vec")
import numpy as np  # noqa: E402

from audioqa.retrieval import (  # noqa: E402
    Chunk, Store, fixed_window_chunks, fts_query, merge_turns, rrf, search_global, search_per_recording,
    segment_chunks, split_long_turns, turn_window_chunks, with_header,
)
from audioqa.retrieval.embed import FakeEmbedder  # noqa: E402
from audioqa.retrieval.rerank import PREFIX, SUFFIX, QwenReranker, rerank_with  # noqa: E402

TEXTS = [
    ("A", "We should use lightweight plastic for the case."),
    ("A", "It is cheap to mould."),
    ("B", "What about the price of the remote control?"),
    ("A", "The selling price is twenty five euros."),
    ("C", "Okay."),
    ("B", "And the production cost is twelve fifty."),
    ("C", "Battery life must be long for the kids."),
    ("A", "The company website shows the fashion slogan."),
]


def segs(prefix="r1", texts=TEXTS):
    out, t = [], 0.0
    for i, (spk, text) in enumerate(texts):
        n = len(text.split())
        words = [{"text": w, "start": t + j * 0.5, "end": t + (j + 1) * 0.5, "speaker": spk} for j, w in enumerate(text.split())]
        out.append({"id": f"{prefix}-{i:05d}", "speaker": spk, "start": t, "end": t + n * 0.5, "text": text, "words": words})
        t += n * 0.5 + 1.0
    return out


def test_segment_chunks_one_per_segment_with_turn():
    ch = segment_chunks(segs(), "r1")
    assert len(ch) == len(TEXTS)
    assert ch[3].turns[0]["speaker"] == "A" and ch[3].start < ch[3].end
    assert ch[0].id == "r1#00000"


def test_merge_turns_joins_same_speaker():
    t = merge_turns(segs())
    assert [x["speaker"] for x in t][:2] == ["A", "B"]
    assert t[0]["text"].startswith("We should") and "cheap to mould" in t[0]["text"]


def test_turn_window_limit_and_overlap():
    ch = turn_window_chunks(segs(), "r1", max_words=15, overlap_turns=1)
    assert len(ch) >= 2
    for c in ch:
        assert c.n_words <= 15 or len(c.turns) == 1
    # overlap: the last turn of a chunk opens the next one
    # (a one-turn chunk cannot overlap: that would repeat the whole chunk)
    pairs = [(a, b) for a, b in zip(ch, ch[1:]) if len(a.turns) >= 2]
    assert pairs
    for a, b in pairs:
        assert a.turns[-1]["text"] == b.turns[0]["text"]
    # every turn is covered
    seen = {t["text"] for c in ch for t in c.turns}
    assert seen == {t["text"] for t in merge_turns(segs())}


def test_turn_window_without_overlap_has_no_repeats():
    ch = turn_window_chunks(segs(), "r1", max_words=15, overlap_turns=0)
    all_turns = [t["text"] for c in ch for t in c.turns]
    assert len(all_turns) == len(set(all_turns))


def talk(n_segments, words_each=20, speaker="A"):
    return segs(texts=[(speaker, " ".join(f"s{i}w{k}" for k in range(words_each)) + ".") for i in range(n_segments)])


def test_long_turn_is_cut_and_keeps_every_word_and_the_times():
    source = talk(100)  # 2,000 words of one speaker
    ch = turn_window_chunks(source, "r", max_words=200, overlap_turns=2)
    assert all(c.n_words <= 200 for c in ch) and len(ch) >= 10
    assert {w for c in ch for w in c.text.split()} == {w for s in source for w in s["text"].split()}
    starts, ends = {s["start"] for s in source}, {s["end"] for s in source}
    assert all(t["start"] in starts and t["end"] in ends for c in ch for t in c.turns)  # measured times, not estimates
    for a, b in zip(ch, ch[1:]):
        assert b.start < a.end < b.end  # neighbours overlap, and each one goes on


def test_one_segment_longer_than_the_limit_is_cut():
    with_times = segs(texts=[("A", "word " * 50), ("B", "short.")])
    without = [{k: v for k, v in s.items() if k != "words"} for s in with_times]
    for source in (with_times, without):
        ch = turn_window_chunks(source, "r", max_words=10, overlap_turns=0)
        assert all(c.n_words <= 10 for c in ch) and sum(c.n_words for c in ch) == 51
        assert [c.start for c in ch] == sorted(c.start for c in ch) and ch[-1].speakers[-1] == "B"


def test_turns_below_the_limit_do_not_change():
    assert split_long_turns(segs(), 200) == merge_turns(segs())
    long = segs(texts=[("B", "Do you want to start?")]) + [dict(s, start=s["start"] + 60, end=s["end"] + 60) for s in talk(30)]
    assert split_long_turns(long, 200)[0] == merge_turns(long)[0]


def test_fixed_window_sizes_overlap_and_times():
    ch = fixed_window_chunks(segs(), "r1", window_words=10, overlap_words=4)
    assert all(c.n_words <= 10 for c in ch)
    assert ch[0].n_words == 10
    first, second = ch[0].text.split(), ch[1].text.split()
    assert first[-4:] == second[:4]
    assert all(c.start < c.end for c in ch)
    assert [c.start for c in ch] == sorted(c.start for c in ch)
    # speaker runs are kept inside a window
    assert any(len(c.turns) > 1 for c in ch)


def test_fixed_window_rejects_bad_overlap():
    with pytest.raises(ValueError):
        fixed_window_chunks(segs(), "r1", window_words=5, overlap_words=5)


def test_fixed_window_without_word_times():
    s = [{"id": "x-0", "speaker": "A", "start": 0.0, "end": 10.0, "text": "one two three four five six"}]
    ch = fixed_window_chunks(s, "x", 3, 0)
    assert len(ch) == 2 and ch[0].end <= ch[1].start + 1e-9


def test_header_text():
    c = segment_chunks(segs(), "r1")[3]
    h = with_header(c, "meeting.wav")
    assert h.startswith("Recording: meeting.wav") and c.text in h


def test_fts_query_is_safe():
    assert fts_query("What's the 'selling price' (twenty-five)?") == '"selling" OR "price" OR "twenty" OR "five" OR "25"'
    assert fts_query("what is the") is None
    assert fts_query('" OR 1=1 --') is not None and "--" not in fts_query('" OR 1=1 --')


@pytest.mark.parametrize(("question", "found"), [
    ("Is the price twenty five Euros?", True), ("Is the price 25 euros?", True), ("Is it 52?", False)])
def test_keyword_search_finds_both_spellings_of_a_number(question, found):
    for text in ("It sells at €25, they said.", "We sell it at twenty five."):
        st = Store(":memory:", 4)
        st.add_recording("r1", "r1")
        st.add_chunks([Chunk("r1", 0, 0, 9, text, [])])
        assert bool(st.bm25_search(question)) is found


def test_small_numbers_add_no_words():
    assert fts_query("Which three versions?") == '"three" OR "versions"'
    assert fts_query("ninety or 12 or 40") == '"ninety" OR "12" OR "40" OR "90" OR "twelve" OR "forty"'


@pytest.mark.parametrize("question", ["What did José say?", "What did JOSE do?", "José’s plan"])
def test_keyword_search_finds_names_with_accents(question):
    st = Store(":memory:", 4)
    st.add_recording("r1", "r1")
    st.add_chunks([Chunk("r1", 0, 0, 9, "José agreed.", []), Chunk("r1", 1, 9, 19, "Nobody else spoke.", [])])
    assert [h.text for h in st.bm25_search(question)] == ["José agreed."]


def test_contractions_are_not_search_words():
    assert fts_query("Why don't they think we've time at two o'clock?") == '"think" OR "time" OR "two" OR "o\'clock"'


def build_store(emb, dim=64):
    st = Store(":memory:", dim)
    for rid in ("r1", "r2"):
        st.add_recording(rid, rid)
        ch = segment_chunks(segs(rid, TEXTS if rid == "r1" else [("A", "The weather in Delhi is hot."), ("B", "Selling price was not discussed here at all.")]), rid)
        st.add_chunks(ch, emb.encode_documents([c.text for c in ch]))
    return st


def test_store_counts_and_bm25_filter():
    emb = FakeEmbedder()
    st = build_store(emb)
    assert st.count() == 10 and st.count("r1") == 8
    h = st.bm25_search("selling price", 5)
    assert h and "selling price" in h[0].text.lower()
    only = st.bm25_search("selling price", 5, ["r1"])
    assert only and all(x.recording_id == "r1" for x in only)
    assert st.bm25_search("zzzzqq", 5) == []
    assert st.bm25_search("the", 5) == []


def test_dense_search_and_partition_filter():
    emb = FakeEmbedder()
    st = build_store(emb)
    q = emb.encode_queries(["production cost twelve fifty"])[0]
    h = st.dense_search(q, 3)
    assert "production cost" in h[0].text
    assert 0.0 < h[0].score <= 1.0001
    h2 = st.dense_search(q, 3, ["r2"])
    assert all(x.recording_id == "r2" for x in h2)
    assert [x.score for x in h] == sorted((x.score for x in h), reverse=True)


def test_rrf_math_and_order():
    emb = FakeEmbedder()
    st = build_store(emb)
    q = emb.encode_queries(["selling price"])[0]
    d = st.dense_search(q, 10)
    b = st.bm25_search("selling price", 10)
    f = rrf([d, b], 5, names=["dense", "bm25"])
    top = f[0]
    rd = next(i for i, h in enumerate(d, 1) if h.chunk_id == top.chunk_id)
    rb = next(i for i, h in enumerate(b, 1) if h.chunk_id == top.chunk_id)
    assert top.score == pytest.approx(1 / (60 + rd) + 1 / (60 + rb))
    assert [x.score for x in f] == sorted((x.score for x in f), reverse=True)
    assert set(top.scores) == {"dense", "bm25"}


def test_rrf_weights_change_order():
    emb = FakeEmbedder()
    st = build_store(emb)
    q = emb.encode_queries(["battery kids"])[0]
    d, b = st.dense_search(q, 10), st.bm25_search("battery kids", 10)
    assert rrf([d, b], 1, weights=[1, 0])[0].chunk_id == d[0].chunk_id
    assert rrf([d, b], 1, weights=[0, 1])[0].chunk_id == b[0].chunk_id


def test_search_global_methods():
    emb = FakeEmbedder()
    st = build_store(emb)
    q = emb.encode_queries(["battery life"])[0]
    for m in ("bm25", "dense", "hybrid"):
        h = search_global(st, m, "battery life", q, k=3)
        assert h and "Battery" in h[0].text


def test_per_recording_merge_modes():
    emb = FakeEmbedder()
    stores = {}
    for rid, tx in (("r1", TEXTS), ("r2", [("A", "Selling price was not discussed here at all."), ("B", "Delhi is hot.")])):
        s = Store(":memory:", 64)
        s.add_recording(rid, rid)
        ch = segment_chunks(segs(rid, tx), rid)
        s.add_chunks(ch, emb.encode_documents([c.text for c in ch]))
        stores[rid] = s
    q = emb.encode_queries(["selling price"])[0]
    by_score = search_per_recording(stores, "dense", "selling price", q, k=4, merge="score")
    assert {h.recording_id for h in by_score} == {"r1", "r2"}
    assert [h.score for h in by_score] == sorted((h.score for h in by_score), reverse=True)
    by_rrf = search_per_recording(stores, "hybrid", "selling price", q, k=4, per_recording_k=2, merge="rrf")
    assert {h.recording_id for h in by_rrf} == {"r1", "r2"}
    with pytest.raises(ValueError):
        search_per_recording(stores, "dense", "x", q, merge="nope")


def test_dim_mismatch_rejected():
    st = Store(":memory:", 8)
    st.add_recording("r", "r")
    ch = segment_chunks(segs("r"), "r")
    with pytest.raises(ValueError):
        st.add_chunks(ch, np.zeros((len(ch), 4), dtype=np.float32))


def test_rerank_with_scorer_orders_by_score():
    emb = FakeEmbedder()
    st = build_store(emb)
    hits = st.bm25_search("price", 5)

    class S:
        def score(self, q, docs):
            return [1.0 if "twenty five" in d else 0.0 for d in docs]

    out = rerank_with(S(), "price", hits, k=2)
    assert "twenty five" in out[0].text and out[0].scores["rerank"] == 1.0 and len(out) == 2


class WordTokenizer:
    def __call__(self, texts):
        one = isinstance(texts, str)
        ids = [t.replace("\n", " \n ").split(" ") for t in ([texts] if one else texts)]
        return {"input_ids": ids[0] if one else ids}

    def pad(self, enc, return_tensors):
        longest = max(len(i) for i in enc["input_ids"])
        return [[""] * (longest - len(i)) + i for i in enc["input_ids"]]


def test_a_long_prompt_keeps_the_end_that_is_scored():
    reranker = object.__new__(QwenReranker)
    reranker.tok, reranker.max_length = WordTokenizer(), 60
    short, long = reranker._encode([f"{PREFIX}a b {SUFFIX}", PREFIX + "word " * 500 + SUFFIX])
    end = WordTokenizer()(SUFFIX)["input_ids"]
    assert len(long) == 60 and long[-len(end):] == end and long[-len(end) - 1] == "word"
    assert [t for t in short if t] == [t for t in WordTokenizer()(f"{PREFIX}a b {SUFFIX}")["input_ids"] if t]


@pytest.mark.parametrize("said, asked", [
    ("José presents the plan.", "And José?"),
    ("Müller agrees.", "Müller?"),
    ("Müller agrees.", "Mu\u0308ller?"),
    ("Patrick O'Brien pays.", "What about O'Brien?"),
    ("Patrick O'Brien pays.", "What about O\u2019Brien's part?"),
])
def test_names_with_accents_or_apostrophes_are_found(said, asked):
    st = Store(":memory:", 8)
    st.add_chunks(segment_chunks(segs("r", [("A", said), ("B", "The case is plastic."), ("A", "Lunch is at noon.")]), "r"))
    assert [h.text for h in st.bm25_search(asked)] == [said]


def test_contractions_are_not_content_words():
    assert fts_query("Why don't they're we'll it\u2019s I'm didn\u2019t") is None
    assert fts_query("What's the team's budget?") == '"team" OR "budget"'
