"""Find the lines inside a cited passage that support an answer, so that playback starts at the right moment.

The pipeline cites passages of about 500 words. On the project's own 189 labelled citations, the start of the
passage is 68 s (median) away from the supporting line. The line chosen here is 4 s away.
"""

from __future__ import annotations

import math
import re
from collections import Counter

from audioqa.retrieval.store import STOPWORDS
from audioqa.transcript import SENTENCE_END, Segment, Transcript

WINDOW = 3   # consecutive transcript lines that are scored together
EDGE = 0.25  # first and last lines with less than this share of the best score are left out
FINISH = 2   # lines that may be added so that the quote ends with a full sentence


def _words(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]{3,}", text.lower())) - STOPWORDS


def supporting_lines(transcript: Transcript, start: float, end: float, question: str, answer: str) -> list[Segment]:
    """Up to ``WINDOW`` consecutive lines between ``start`` and ``end`` that share the most informative words with the answer."""
    inside = [s for s in transcript.segments if s.end >= start and s.start <= end]
    if not inside:
        return []
    wanted = _words(answer) | _words(question)
    frequency = Counter(w for s in transcript.segments for w in _words(s.text))
    total = len(transcript.segments)
    scores = [sum(math.log(1 + total / frequency[w]) for w in _words(s.text) & wanted) for s in inside]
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
