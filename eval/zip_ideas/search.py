"""Idea 2: the keyword query of the package against the current one, on the 575 development questions (CPU, no model).

python eval/zip_ideas/search.py <checkout with the new query> <app checkout with the data> <folder with levers/data/lever_manifest.json>
"""
import importlib.util
import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "eval")]
from audioqa.align import relabel_speakers, repair_sentences  # noqa: E402
from audioqa.retrieval import CHUNKERS, with_header  # noqa: E402
from audioqa.retrieval import store as old  # noqa: E402
from audioqa.transcript import Word, build_segments  # noqa: E402
from library_retrieval import covers, required_places  # noqa: E402

RRF_K = 60


def package_store(checkout: Path):
    """The store module of another checkout, beside the current one."""
    spec = importlib.util.spec_from_file_location("audioqa.retrieval.store_package", checkout / "audioqa/retrieval/store.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def lines(path):
    return [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()]


def group(q):
    return q["meetings"][0][:6] if len(q["meetings"]) == 1 else "several"


def paired(before, after, groups, seed=115):
    d = np.array(after, float) - np.array(before, float)
    names, ix = np.unique(groups, return_inverse=True)
    n, s = np.bincount(ix), np.bincount(ix, weights=d)
    draws = np.random.default_rng(seed).integers(0, len(names), (4000, len(names)))
    lo, hi = np.quantile(s[draws].sum(1) / n[draws].sum(1), [.025, .975])
    return (f"n={len(d)} {100 * np.mean(before):.2f} -> {100 * np.mean(after):.2f} ({100 * d.mean():+.2f} [{100 * lo:+.2f}, {100 * hi:+.2f}], "
            f"{len(names)} groups), better {(d > 1e-9).sum()}, worse {(d < -1e-9).sum()}")


def share(hits, q):
    return float(np.mean([any(covers(h, iv) for h in hits for iv in place) for place in required_places(q)]))


def segments_of(app, m, repair=True):
    segments = json.loads((app / f"eval/results/transcripts_library/{m}.json").read_text())["segments"]
    if not repair:
        return segments
    return build_segments(relabel_speakers(repair_sentences([Word(**w) for s in segments for w in s["words"]])), m)


def build(app, meetings):
    st = old.Store(":memory:", 4)
    for m in meetings:
        chunks = CHUNKERS["turn500_o2"](segments_of(app, m), m)
        st.add_recording(m, m)
        st.add_chunks(chunks, None, [with_header(c, f"{m}.wav") for c in chunks])
    return st


class Vectors:
    """The saved index of the 60 meetings: exact cosine search in numpy, as sqlite-vec does it."""

    def __init__(self, app):
        import sqlite3
        import sqlite_vec

        path = app / "eval/results/library/db/harrier-0.6b/turn500_o2+hdr.sqlite"
        self.st = old.Store(":memory:", 1024)
        db = sqlite3.connect(f"file:{path}?mode=ro&immutable=1", uri=True)
        db.enable_load_extension(True)
        sqlite_vec.load(db)
        rows = db.execute("SELECT rowid, id, recording_id, ordinal, start, end, text, turns_json FROM chunks ORDER BY rowid").fetchall()
        vec = dict(db.execute("SELECT rowid, embedding FROM chunks_vec").fetchall())
        self.x = np.stack([np.frombuffer(vec[r[0]], np.float32) for r in rows])
        self.x = self.x / np.linalg.norm(self.x, axis=1, keepdims=True)
        self.rec, self.ids = np.array([r[2] for r in rows]), [r[0] for r in rows]
        from audioqa.retrieval.chunking import Chunk

        for r in rows:
            self.st.db.execute("INSERT INTO chunks(rowid,id,recording_id,ordinal,start,end,text,turns_json) VALUES (?,?,?,?,?,?,?,?)", r)
            c = Chunk(r[2], r[3], r[4], r[5], r[6], json.loads(r[7]))
            self.st.db.execute("INSERT INTO chunks_fts(rowid,text) VALUES (?,?)", (r[0], with_header(c, f"{r[2]}.wav")))
        self.hit = {h.chunk_rowid: h for h in self.st._hits([(i, 0.0) for i in self.ids])}
        self.queries = np.load(app / "eval/results/library/queries_harrier-0.6b.npy")
        self.at = {i: n for n, i in enumerate(json.loads((app / "eval/results/library/query_latency_harrier-0.6b.json").read_text())["ids"])}

    def dense(self, qid, k, scope):
        s = self.x @ self.queries[self.at[qid]]
        if scope:
            s = np.where(np.isin(self.rec, scope), s, -9)
        order = np.argsort(-s, kind="stable")[:k]
        return [self.ids[i] for i in order if s[i] > -9]


def fuse(a, b, k=20):
    score = {}
    for lst in (a, b):
        for rank, cid in enumerate(lst, 1):
            score[cid] = score.get(cid, 0) + 1 / (RRF_K + rank)
    return sorted(score, key=lambda c: -score[c])[:k]


def ask(st, query, k, scope):
    """bm25_search with a query that is already built."""
    if query is None:
        return []
    keep, old.fts_query = old.fts_query, lambda _: query
    try:
        return st.bm25_search("", k, scope)
    finally:
        old.fts_query = keep


def parts_of(new, question):
    """The current query with one change of the package at a time, as lists of words."""
    now = re.findall(r'"([^"]+)"', old.fts_query(question) or "")
    tokens = new.query_words(question)
    numbers = [n for n in new._number_forms(tokens) if n not in now]
    words = [w for w in dict.fromkeys(tokens) if w not in new.STOPWORDS and w not in ("s", "t")]
    accents = any(ord(c) > 127 and c.isalpha() for c in question)
    return {"numbers": bool(numbers), "accents": accents, "contractions and apostrophes": words != now and not accents}


def respell(new, question):
    """The question with its first number from 10 to 99 in the other spelling, or None."""
    m = re.search(r"(?<![\d.,$€£:%-])([1-9]\d)(?![\d.,:%-]*\d|%|th|st|nd|rd|s)\b", question)
    if m:
        return question[:m.start()] + new._number_forms([m[1]])[0] + question[m.end():]
    word = "|".join(new._TENS)
    ones = "|".join(new._ONES[1:10])
    m = re.search(rf"\b(?:(?:{word})(?:[ -](?:{ones}))?|{'|'.join(new._ONES[10:])})\b", question, re.I)
    return question[:m.start()] + new._number_forms(re.findall(r"[a-z]+", m[0].lower()))[0] + question[m.end():] if m else None


def main():
    new = package_store(Path(sys.argv[1]))
    app, levers = Path(sys.argv[2]), Path(sys.argv[3])
    dev = json.loads((levers / "levers/data/lever_manifest.json").read_text())["ids"]
    Q = {q["id"]: q for q in lines(app / "eval/questions/test_v3.jsonl")}
    saved = json.loads((app / "eval/results/final/retrieval.json").read_text())["rows"]
    meetings = sorted(p.stem for p in (app / "eval/results/transcripts_library").glob("*.json"))
    st = build(app, meetings)
    changed = [i for i in dev if old.fts_query(Q[i]["question"]) != new.fts_query(Q[i]["question"])]
    kinds = {i: parts_of(new, Q[i]["question"]) for i in changed}
    print(f"passages {st.count()}; the query changes for {len(changed)} of {len(dev)} questions:", {k: sum(v[k] for v in kinds.values()) for k in next(iter(kinds.values()))})
    test = [i for i in dev if Q[i]["answerable"] and Q[i].get("aligned", True) and any(required_places(Q[i]))]
    print(f"with places {len(test)}, of these with a changed query {len(set(test) & set(changed))}")
    for where, scope in (("all 60 recordings", lambda i: None), ("selected recordings", lambda i: saved[i]["scope"] or None)):
        a = {i: ask(st, old.fts_query(Q[i]["question"]), 20, scope(i)) for i in dev}
        b = {i: ask(st, new.fts_query(Q[i]["question"]), 20, scope(i)) for i in dev}
        ids = lambda x, k: [h.chunk_id for h in x[:k]]
        print(f"\nkeyword search, {where}: other top 5 in {sum(ids(a[i], 5) != ids(b[i], 5) for i in dev)}, other top 20 in {sum(ids(a[i], 20) != ids(b[i], 20) for i in dev)} of {len(dev)}")
        for k in (5, 20):
            print(f"  top {k:2d}: " + paired([share(a[i][:k], Q[i]) for i in test], [share(b[i][:k], Q[i]) for i in test], [group(Q[i]) for i in test]))
            for i in test:
                x, y = share(a[i][:k], Q[i]), share(b[i][:k], Q[i])
                if x != y:
                    print(f"      {'gain' if y > x else 'LOSS'} {i}: {[n for n, v in kinds[i].items() if v]}")
    V = Vectors(app)
    print("\nfull search on the saved index (vectors and reranker scores of the published run)")
    same = unknown = 0
    for where, scope in (("selected recordings", lambda i: saved[i]["scope"] or None), ("all 60 recordings", lambda i: None)):
        pools, tops, moved, small = {}, {}, [], 0
        for i in dev:
            d = V.dense(i, 50, scope(i))
            pools[i] = [fuse(d, [h.chunk_rowid for h in ask(V.st, f(Q[i]["question"]), 50, scope(i))]) for f in (old.fts_query, new.fts_query)]
            pools[i] = [[V.hit[r] for r in p] for p in pools[i]]
            if {h.chunk_id for h in pools[i][0]} != {h.chunk_id for h in pools[i][1]}:
                moved.append(i)
            if scope(i):
                rank = {h["chunk_id"]: n for n, h in enumerate(saved[i]["hits"])}
                same += set(rank) == {h.chunk_id for h in pools[i][0]}
                small += len(pools[i][0]) == int(np.isin(V.rec, scope(i)).sum())
                if all(h.chunk_id in rank for h in pools[i][1]):
                    tops[i] = [sorted(p, key=lambda h: rank[h.chunk_id])[:5] for p in pools[i]]
                else:
                    unknown += 1
        print(f"  {where}: other pool of 20 in {len(moved)} of {len(dev)}")
        print("    pool   " + paired(*[[share(pools[i][n], Q[i]) for i in test] for n in (0, 1)], [group(Q[i]) for i in test]))
        if tops:
            t = [i for i in test if i in tops]
            print(f"    replayed pool equals the saved one in {same} of {sum(bool(scope(i)) for i in dev)}; the pool holds the whole recording in {small}; final order not known for {unknown}")
            print("    top 5  " + paired(*[[share(tops[i][n], Q[i]) for i in t] for n in (0, 1)], [group(Q[i]) for i in t]) +
                  f"; other top 5 in {sum([h.chunk_id for h in tops[i][0]] != [h.chunk_id for h in tops[i][1]] for i in tops)}")
    other = {i: respell(new, Q[i]["question"]) for i in test}
    other = {i: v for i, v in other.items() if v}
    print(f"\nextra test, number in the other spelling: {len(other)} questions, for example {list(other.values())[:3]}")
    for k in (5, 20) if other else ():
        v = [[share(ask(st, f(t), k, None), Q[i]) for i, t in other.items()] for f in (old.fts_query, new.fts_query)]
        print(f"  all 60 recordings, top {k:2d}: " + paired(*v, [group(Q[i]) for i in other]))


if __name__ == "__main__":
    main()
