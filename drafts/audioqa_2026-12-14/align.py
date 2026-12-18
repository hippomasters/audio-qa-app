"""Stage 4: give every ASR word a speaker, then group words into transcript segments.

A word belongs to the diarization turn it overlaps most in time; a word that overlaps
no turn (VAD/diarization disagreement) takes the nearest turn. Segments break on a
speaker change, a long pause, a sentence end once long enough, or a hard word cap.
"""

from __future__ import annotations

import bisect

SENTENCE_END = (".", "?", "!", "…")


def _overlap(a0: float, a1: float, b0: float, b1: float) -> float:
    return max(0.0, min(a1, b1) - max(a0, b0))


def assign_speakers(words: list[dict], turns: list[dict], default: str = "SPEAKER_00") -> list[dict]:
    """Return copies of ``words`` with a ``speaker`` key (max time-overlap rule)."""
    if not turns:
        return [dict(w, speaker=default) for w in words]
    turns = sorted(turns, key=lambda t: t["start"])
    starts = [t["start"] for t in turns]
    out = []
    for w in words:
        w0, w1 = w["start"], max(w["end"], w["start"])
        # Candidate turns: those starting before the word ends (scan back a little).
        hi = bisect.bisect_right(starts, w1)
        best, best_ov = None, 0.0
        for t in turns[max(0, hi - 8):hi]:
            ov = _overlap(w0, w1, t["start"], t["end"])
            if ov > best_ov:
                best, best_ov = t, ov
        if best is None:
            mid = (w0 + w1) / 2
            best = min(turns, key=lambda t: 0.0 if t["start"] <= mid <= t["end"]
                       else min(abs(mid - t["start"]), abs(mid - t["end"])))
        out.append(dict(w, speaker=best["speaker"]))
    return out


def join_words(words: list[dict]) -> str:
    """Whisper words carry their own leading space; tolerate words without one."""
    text = ""
    for w in words:
        token = w["word"]
        if text and not token.startswith((" ", "'")) and not token[:1] in ",.?!;:%":
            text += " "
        text += token
    return " ".join(text.split())


def build_segments(
    words: list[dict],
    max_pause: float = 1.2,
    min_words_sentence: int = 12,
    max_words: int = 60,
) -> list[dict]:
    """Group speaker-labelled words into ``{'id','speaker','start','end','text'}`` segments."""
    segments: list[dict] = []
    cur: list[dict] = []

    def flush() -> None:
        if cur:
            segments.append({
                "id": len(segments),
                "speaker": cur[0]["speaker"],
                "start": round(cur[0]["start"], 3),
                "end": round(max(x["end"] for x in cur), 3),
                "text": join_words(cur),
            })
            cur.clear()

    for w in words:
        if cur:
            prev = cur[-1]
            if (
                w["speaker"] != prev["speaker"]
                or w["start"] - prev["end"] > max_pause
                or len(cur) >= max_words
                or (len(cur) >= min_words_sentence and prev["word"].rstrip().endswith(SENTENCE_END))
            ):
                flush()
        cur.append(w)
    flush()
    return segments


def align(words: list[dict], turns: list[dict]) -> list[dict]:
    return build_segments(assign_speakers(words, turns))
