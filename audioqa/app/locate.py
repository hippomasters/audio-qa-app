from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Iterable

from audioqa.retrieval.store import STOPWORDS
from audioqa.transcript import SENTENCE_END, Segment, Transcript

WINDOW = 3
EDGE = 0.25
FINISH = 2
REST = 0.25


def _words(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]{3,}", text.lower())) - STOPWORDS


def without_labels(text: str, labels: Iterable[str]) -> str:
    known = [re.escape(name) for name in sorted({n for n in labels if n}, key=len, reverse=True)]
    return re.sub(rf"(?<!\w)(?:{'|'.join([*known, '[Ss]peaker [0-9]+'])})(?!\w)", " ", text)


def shares_words(lines: list[Segment], text: str) -> bool:
    wanted = _words(text)
    return any(_words(s.text) & wanted for s in lines)


def _weights(transcript: Transcript) -> dict[str, float]:
    frequency = Counter(w for s in transcript.segments for w in _words(s.text))
    return {w: math.log(1 + len(transcript.segments) / n) for w, n in frequency.items()}


def supporting_lines(transcript: Transcript, start: float, end: float, question: str, answer: str) -> list[Segment]:
    inside = [s for s in transcript.segments if s.end >= start and s.start <= end]
    if not inside:
        return []
    wanted = _words(answer) | _words(question)
    weight = _weights(transcript)
    cited = [s.end > start and s.start < end for s in inside]
    if not any(cited):
        cited = [True] * len(inside)
    scores = [sum(weight[w] for w in _words(s.text) & wanted) if c else 0.0 for s, c in zip(inside, cited, strict=True)]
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


def remaining_lines(transcript: Transcript, start: float, end: float, answer: str, shown: list[Segment]) -> list[Segment]:
    weight = _weights(transcript)

    def found(lines: list[Segment], wanted: set[str]) -> set[str]:
        return {w for s in lines for w in _words(s.text)} & wanted

    def score(words: set[str]) -> float:
        return sum(weight[w] for w in words)

    inside = [s for s in transcript.segments if s.end > start and s.start < end]
    wanted = found(inside, _words(answer))
    left = wanted - found(shown, wanted)
    if not left:
        return []
    taken = {id(s) for s in shown}
    windows = [w for w in (inside[i:i + WINDOW] for i in range(len(inside))) if not taken & {id(s) for s in w}]
    best = max(windows, key=lambda w: score(found(w, left)), default=[])
    if score(found(best, left)) < REST * score(wanted):
        return []
    while len(best) > 1 and not found(best[:1], left):
        best = best[1:]
    while len(best) > 1 and not found(best[-1:], left):
        best = best[:-1]
    return best
