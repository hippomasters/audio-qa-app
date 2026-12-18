"""Citation check and refusal rule.

The answer model returns numbers that point at the chunks of its prompt.
This module drops every number that does not point at a chunk of that prompt,
maps the rest to recording, speaker and time, and decides to refuse.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

REFUSAL_TEXT = "The recording does not contain the answer to this question."


@dataclass
class Citation:
    n: int                     # number of the chunk in the prompt (1-based)
    chunk_id: str
    recording_id: str
    speakers: list[str]
    start: float
    end: float
    text: str
    turns: list[dict] = field(default_factory=list)


@dataclass
class Verified:
    answer: str
    answerable: bool
    citations: list[Citation]
    dropped: list = field(default_factory=list)   # citation values that were not in the context
    refusal_reason: str | None = None             # None when the answer stands


def parse_citation(value, chunk_ids: list[str]) -> int | None:
    """Return the 1-based chunk number for one raw citation value, or None when it is not in the context.

    Accepted forms: 3, "3", "[3]", "S3", or a full chunk id that is in the context.
    """
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        n = value
    elif isinstance(value, str):
        s = value.strip()
        if s in chunk_ids:
            return chunk_ids.index(s) + 1
        m = re.fullmatch(r"\[?\s*(?:S|chunk\s*)?(\d+)\s*\]?", s, flags=re.I)
        if not m:
            return None
        n = int(m.group(1))
    else:
        return None
    return n if 1 <= n <= len(chunk_ids) else None


def verify(raw: dict | None, hits: list, rerank_floor: float | None = None, top_score: float | None = None) -> Verified:
    """Check a parsed model output against the chunks (``hits``) that were in the prompt.

    Refuse when: the output is not valid, the model says answerable=false, no citation is valid,
    the answer text is empty, or (optional rule) the best reranker score is below ``rerank_floor``.
    """
    if not isinstance(raw, dict):
        return Verified(REFUSAL_TEXT, False, [], refusal_reason="invalid_output")
    ids = [h.chunk_id for h in hits]
    cites: list[Citation] = []
    dropped: list = []
    seen: set[int] = set()
    values = raw.get("citations")
    if not isinstance(values, list):
        values = [] if values is None else [values]
    for v in values:
        n = parse_citation(v, ids)
        if n is None:
            dropped.append(v)
            continue
        if n in seen:
            continue
        seen.add(n)
        h = hits[n - 1]
        speakers: list[str] = []
        for t in h.turns:
            if t["speaker"] not in speakers:
                speakers.append(t["speaker"])
        cites.append(Citation(n, h.chunk_id, h.recording_id, speakers, h.start, h.end, h.text, h.turns))
    cites.sort(key=lambda c: c.n)
    answer = str(raw.get("answer") or "").strip()
    flag = raw.get("answerable")
    answerable = flag is True or (isinstance(flag, str) and flag.strip().lower() == "true")
    if not answerable:
        return Verified(REFUSAL_TEXT, False, [], dropped, "model_flag")
    if not cites:
        return Verified(REFUSAL_TEXT, False, [], dropped, "no_valid_citation")
    if not answer:
        return Verified(REFUSAL_TEXT, False, [], dropped, "empty_answer")
    if rerank_floor is not None and top_score is not None and top_score < rerank_floor:
        return Verified(REFUSAL_TEXT, False, [], dropped, "score_floor")
    return Verified(answer, True, cites, dropped, None)
