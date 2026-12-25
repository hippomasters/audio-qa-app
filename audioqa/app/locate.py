from __future__ import annotations

import math
import re
from collections import Counter

from audioqa.retrieval.store import STOPWORDS
from audioqa.transcript import SENTENCE_END, Segment, Transcript

WINDOW = 3
EDGE = 0.25
FINISH = 2


def _words(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]{3,}", text.lower())) - STOPWORDS


def shares_words(lines: list[Segment], text: str) -> bool:
    wanted = _words(text)
    return any(_words(s.text) & wanted for s in lines)


def supporting_lines(transcript: Transcript, start: float, end: float, question: str, answer: str) -> list[Segment]:
    inside = [s for s in transcript.segments if s.end >= start and s.start <= end]
    if not inside:
        return []
    wanted = _words(answer) | _words(question)
    frequency = Counter(w for s in transcript.segments for w in _words(s.text))
    total = len(transcript.segments)
    cited = [s.end > start and s.start < end for s in inside]
    if not any(cited):
        cited = [True] * len(inside)
    scores = [sum(math.log(1 + total / frequency[w]) for w in _words(s.text) & wanted) if c else 0.0 for s, c in zip(inside, cited, strict=True)]
    if not any(scores):
        return [s for s, c in zip(inside, cited, strict=True) if c][:WINDOW]
    first = max(range(len(inside)), key=lambda i: sum(scores[i:i + WINDOW]))
    last = min(first + WINDOW, len(inside))
    weak = EDGE * max(scores[first:last])
    while last - first > 1 and scores[first] <= weak:
        first += 1
    while last - first > 1 and scores[last - 1] <= weak:
        last -= 1
    end = last
    while end < len(inside) and end < last + FINISH and not inside[end - 1].text.endswith(SENTENCE_END) \
            and inside[end].speaker == inside[end - 1].speaker:
        end += 1
    return inside[first:end]
