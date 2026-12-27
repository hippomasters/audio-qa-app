"""Questions about a named person over several recordings ("What did Anna say about the price?").

The passages carry labels of the diarization, not names, so no search method knows in which recordings Anna speaks. When the
question names a person of at most half of the searched recordings, the passages are also ranked by what this person says in them.

This list only adds: the normal passages all stay, in the same order, and at most `ADDED` passages of the list follow them. A name can
point at the wrong recording, so it never replaces a passage. A name that fits more than half of the recordings changes nothing.
"""

from __future__ import annotations

import re
import sqlite3
from dataclasses import replace

from .store import STOPWORDS, Hit, Store, fts_query

CANDIDATES = 200
ADDED = 2  # passages after the normal ones, only for a question that names a person


def _whole(text: str, question: str, flags: int = 0) -> re.Match | None:
    return re.search(rf"(?<!\w){re.escape(text)}(?!\w)", question, flags)


def _part(name: str, question: str) -> re.Match | None:
    """One word of a name, with its capital letter: "Anna" for "Anna Berg"."""
    if re.search(r"\d", name):
        return None  # "Speaker 2"
    for word in name.split():
        if len(word) > 1 and word[0].isupper():
            m = _whole(word, question)
            if m and (m.start() > 0 or word.lower() not in STOPWORDS):
                return m
    return None


def named_speakers(question: str, speakers: dict[str, dict[str, str]] | None) -> tuple[dict[str, set[str]], str]:
    """`speakers`: recording -> label -> name. Returns the labels that the question names, and the question without the names.

    Full names count in any case. A part of a name counts only outside the full names, so "the Industrial Designer" does not
    also mean "User Interface Designer". Names that are common words ("Will") need the capital letter.
    """
    people = [(rid, label, " ".join(name.split())) for rid, names in (speakers or {}).items() for label, name in names.items()]
    found: dict[str, set[str]] = {}
    topic, open_ = question, []
    for rid, label, name in people:
        if name and name.lower() not in STOPWORDS and _whole(name, question, re.IGNORECASE):
            found.setdefault(rid, set()).add(label)
            topic = re.sub(rf"(?<!\w){re.escape(name)}(?!\w)", " ", topic, flags=re.IGNORECASE)
        else:
            open_.append((rid, label, name))
    rest = topic
    for rid, label, name in open_:
        m = _part(name, rest)
        if m:
            found.setdefault(rid, set()).add(label)
            topic = re.sub(rf"(?<!\w){re.escape(m.group(0))}(?!\w)", " ", topic)
    return found, topic


def searched_recordings(store: Store, recording_ids: list[str] | None) -> set[str]:
    return set(recording_ids) if recording_ids else {rid for (rid,) in store.db.execute("SELECT id FROM recordings")}


def person_recordings(question: str, speakers: dict[str, dict[str, str]] | None, searched: list[str] | set[str]) -> list[str]:
    scope = set(searched)
    found = scope.intersection(named_speakers(question, speakers)[0])
    return sorted(found) if found != scope else []


def speaker_search(store: Store, question: str, speakers: dict[str, dict[str, str]] | None, recording_ids: list[str] | None = None,
                   k: int = 50) -> list[Hit]:
    """Passages in which a person named in the question says the other words of the question.

    Empty when the question names nobody, or when the name does not tell the searched recordings apart.
    """
    found, topic = named_speakers(question, speakers)
    searched = searched_recordings(store, recording_ids)
    found = {rid: labels for rid, labels in found.items() if rid in searched}
    query = fts_query(topic)
    if not found or 2 * len(found) > len(searched) or query is None:
        return []
    hits = store.bm25_search(topic, CANDIDATES, list(found))
    db = sqlite3.connect(":memory:")
    try:
        db.execute("CREATE VIRTUAL TABLE said USING fts5(text, tokenize='porter unicode61')")
        db.executemany("INSERT INTO said(rowid, text) VALUES (?,?)",
                       [(i, " ".join(t["text"] for t in h.turns if t["speaker"] in found[h.recording_id])) for i, h in enumerate(hits)])
        rows = db.execute("SELECT rowid, bm25(said) FROM said WHERE said MATCH ? ORDER BY bm25(said), rowid LIMIT ?", (query, k)).fetchall()
    finally:
        db.close()
    return [replace(hits[i], score=-score) for i, score in rows]


def join_speaker(normal: list[Hit], said: list[Hit]) -> list[Hit]:
    """The normal hits in their order, then the best `ADDED` of `said` that are not among them, marked "added" in `scores`.

    `scores["speaker"]` keeps the score of `speaker_search`, also for a normal hit.
    """
    score = {h.chunk_id: h.score for h in said}
    known = {h.chunk_id for h in normal}
    out = [replace(h, scores={**(h.scores or {}), "speaker": score[h.chunk_id]}) if h.chunk_id in score else h for h in normal]
    new = [h for h in said if h.chunk_id not in known][:ADDED]
    return out + [replace(h, scores={"speaker": h.score, "added": 1.0}) for h in new]


def top_with_speaker(hits: list[Hit], k: int) -> list[Hit]:
    """The first `k` of the normal hits, then at most `ADDED` others in the order of `speaker_search`.

    Hits marked "added" do not compete for the first `k` places, so a reranker that scores them cannot push a normal hit out.
    """
    top = [h for h in hits if "added" not in (h.scores or {})][:k]
    kept = {h.chunk_id for h in top}
    said = [h for h in hits if "speaker" in (h.scores or {}) and h.chunk_id not in kept]
    return top + sorted(said, key=lambda h: -h.scores["speaker"])[:ADDED]
