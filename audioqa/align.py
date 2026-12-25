"""Stage 4 - align: give every ASR word a speaker from the diarization turns.

Rule: the speaker whose turns overlap the word for the longest total time wins. Turns of
different speakers may overlap (overlapped speech); the speaker with most overlap is chosen.
A word that overlaps no turn takes the nearest turn within ``max_gap`` seconds. If there is
none, it takes the speaker of the previous word (or the next word, at the start).
A word that lies completely inside the turns of two speakers goes to the one who says the rest of the sentence (`settle_overlaps`).
Then the stray words of a sentence go to the main speaker of that sentence (`repair_sentences`).
"""

from __future__ import annotations

import bisect
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass
from itertools import accumulate

from .transcript import SENTENCE_END, Segment, Word, build_segments


@dataclass(frozen=True)
class Turn:
    speaker: str
    start: float
    end: float


def speech_per_word(words: list[Word], turns: list[Turn]) -> Iterator[dict[str, float]]:
    """For each word: the seconds that each speaker talks during it.

    ``turns`` must be sorted by start time. The speaker of the turn that started last comes first.
    """
    starts = [t.start for t in turns]
    prefix_max_end = list(accumulate((t.end for t in turns), max))
    for w in words:
        w0, w1 = w.start, max(w.end, w.start + 0.01)
        overlap: dict[str, float] = {}
        i = bisect.bisect_left(starts, w1) - 1  # turns[: i + 1] start before the word ends
        while i >= 0 and prefix_max_end[i] > w0:
            t = turns[i]
            ov = min(w1, t.end) - max(w0, t.start)
            if ov > 0:
                overlap[t.speaker] = overlap.get(t.speaker, 0.0) + ov
            i -= 1
        yield overlap


def assign_speakers(words: list[Word], turns: list[Turn], max_gap: float = 1.0, default: str = "SPEAKER_00") -> list[Word]:
    """Return new words with ``speaker`` set. Input words must be sorted by start time."""
    if not turns:
        return [Word(w.text, w.start, w.end, default) for w in words]
    turns = sorted(turns, key=lambda t: (t.start, t.end))
    starts = [t.start for t in turns]
    latest_end = list(accumulate((t.end for t in turns), max))

    labels: list[str | None] = []
    for w, overlap in zip(words, speech_per_word(words, turns)):
        if overlap:
            labels.append(max(overlap.items(), key=lambda kv: kv[1])[0])
            continue
        w1 = max(w.end, w.start + 0.01)
        mid = (w.start + w1) / 2
        best, best_d = None, max_gap
        first = bisect.bisect_left(latest_end, mid - max_gap)  # all turns before this one end too early
        for t in turns[first:bisect.bisect_right(starts, mid + max_gap)]:
            d = 0.0 if t.start <= mid <= t.end else min(abs(mid - t.start), abs(mid - t.end))
            if d <= best_d:
                best, best_d = t.speaker, d
        labels.append(best)

    # Words with no turn near them: copy the previous label (or the next one at the start).
    last = next((x for x in labels if x is not None), default)
    out: list[Word] = []
    for w, label in zip(words, labels):
        if label is None:
            label = last
        last = label
        out.append(Word(w.text, w.start, w.end, label))
    return out


def sentences(words: list[Word], max_pause: float = 1.0) -> Iterator[tuple[int, int]]:
    """First and last-plus-one word of each sentence. A pause longer than ``max_pause`` also ends a sentence."""
    first = 0
    for i, w in enumerate(words, 1):
        if i == len(words) or w.text.rstrip().endswith(SENTENCE_END) or words[i].start - w.end > max_pause:
            yield first, i
            first = i


def settle_overlaps(words: list[Word], turns: list[Turn], tolerance: float = 0.01) -> list[Word]:
    """Choose the speaker of a word when several people talk during the whole word.

    The overlap time is then equal and says nothing. The word goes to the one of them who has the most clear words in the
    same sentence. Without clear words (a short reply during the speech of another person) the word keeps its speaker.
    """
    rivals: list[set[str]] = []
    for overlap in speech_per_word(words, sorted(turns, key=lambda t: (t.start, t.end))):
        most = max(overlap.values(), default=0.0)
        rivals.append({s for s, seconds in overlap.items() if seconds > most - tolerance})
    out = list(words)
    for first, end in sentences(words):
        clear = Counter(words[i].speaker for i in range(first, end) if len(rivals[i]) < 2)
        for i in range(first, end):
            ranked = sorted(rivals[i], key=lambda s: -clear[s])
            if len(ranked) > 1 and clear[ranked[0]] > clear[ranked[1]]:
                out[i] = Word(words[i].text, words[i].start, words[i].end, ranked[0])
    return out


def repair_sentences(words: list[Word], share: float = 0.75, max_moved: int = 5, max_pause: float = 1.0) -> list[Word]:
    """Give the few stray words of a sentence to the speaker who says the rest of it.

    Diarization borders are often some words early or late. The speech model writes sentence ends, so a sentence
    with one clear main speaker shows where the border belongs. A long pause also ends a sentence.
    """
    out: list[Word] = []
    for first, end in sentences(words, max_pause):
        sentence = words[first:end]
        main, n = Counter(w.speaker for w in sentence).most_common(1)[0]
        if share * len(sentence) <= n < len(sentence) and len(sentence) - n <= max_moved:
            sentence = [Word(w.text, w.start, w.end, main) for w in sentence]
        out.extend(sentence)
    return out


def relabel_speakers(words: list[Word]) -> list[Word]:
    """Rename speakers to SPEAKER_00, SPEAKER_01, ... in order of first spoken word."""
    mapping: dict[str, str] = {}
    out = []
    for w in words:
        if w.speaker not in mapping:
            mapping[w.speaker] = f"SPEAKER_{len(mapping):02d}"
        out.append(Word(w.text, w.start, w.end, mapping[w.speaker]))
    return out


def align(words: list[Word], turns: list[Turn], recording_id: str) -> list[Segment]:
    """Words + diarization turns -> speaker segments."""
    return build_segments(relabel_speakers(repair_sentences(settle_overlaps(assign_speakers(words, turns), turns))), recording_id)
