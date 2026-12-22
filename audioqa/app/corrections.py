from __future__ import annotations

from dataclasses import replace
from difflib import SequenceMatcher

from audioqa.transcript import Segment, Word


def corrected(segment: Segment, text: str) -> Segment:
    tokens = text.split()
    old = segment.words
    words: list[Word] = []
    for kind, i, j, a, b in SequenceMatcher(None, [w.text for w in old], tokens, autojunk=False).get_opcodes():
        if kind == "equal":
            words += old[i:j]
            continue
        start = old[i].start if i < j else (old[i - 1].end if i > 0 else segment.start)
        end = old[j - 1].end if i < j else (old[i].start if i < len(old) else segment.end)
        step = max(end - start, 0.0) / max(b - a, 1)
        words += [Word(token, start + n * step, start + (n + 1) * step, segment.speaker) for n, token in enumerate(tokens[a:b])]
    return replace(segment, text=" ".join(tokens), words=words)
