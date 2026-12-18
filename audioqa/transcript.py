"""Transcript data model: words and segments with speaker and time, plus SRT / TXT / JSON export."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field

SCHEMA_VERSION = 1
SENTENCE_END = (".", "?", "!", "…")


@dataclass
class Word:
    text: str
    start: float
    end: float
    speaker: str | None = None


@dataclass
class Segment:
    id: str            # "<recording id>-<index, 5 digits>": same input and models give the same ids
    speaker: str
    start: float
    end: float
    text: str
    words: list[Word] = field(default_factory=list)


@dataclass
class Transcript:
    recording_id: str
    name: str
    duration_s: float
    segments: list[Segment]
    models: dict = field(default_factory=dict)    # e.g. {"asr": "...", "diarization": "..."}
    timings: dict = field(default_factory=dict)   # seconds per stage, plus "total"
    turns: list[dict] = field(default_factory=list)  # raw diarization turns {speaker, start, end} (may overlap)
    schema_version: int = SCHEMA_VERSION

    @property
    def words(self) -> list[Word]:
        return [w for s in self.segments for w in s.words]

    @property
    def speakers(self) -> list[str]:
        seen: list[str] = []
        for s in self.segments:
            if s.speaker not in seen:
                seen.append(s.speaker)
        return seen

    def to_dict(self) -> dict:
        return asdict(self)

    def to_json(self, indent: int | None = 1) -> str:
        return json.dumps(self.to_dict(), indent=indent, ensure_ascii=False)

    @classmethod
    def from_dict(cls, d: dict) -> "Transcript":
        segs = [
            Segment(
                id=s["id"], speaker=s["speaker"], start=s["start"], end=s["end"], text=s["text"],
                words=[Word(**w) for w in s.get("words", [])],
            )
            for s in d["segments"]
        ]
        return cls(
            recording_id=d["recording_id"], name=d["name"], duration_s=d["duration_s"], segments=segs,
            models=d.get("models", {}), timings=d.get("timings", {}), turns=d.get("turns", []),
            schema_version=d.get("schema_version", SCHEMA_VERSION),
        )

    @classmethod
    def from_json(cls, text: str) -> "Transcript":
        return cls.from_dict(json.loads(text))

    def to_txt(self, names: dict[str, str] | None = None) -> str:
        return to_txt(self, names)

    def to_srt(self, names: dict[str, str] | None = None) -> str:
        return to_srt(self, names)


def join_words(words: list[Word]) -> str:
    """Join word texts with single spaces."""
    return " ".join(w.text.strip() for w in words if w.text.strip())


def build_segments(
    words: list[Word],
    recording_id: str,
    max_pause: float = 1.2,
    min_words_sentence: int = 12,
    max_words: int = 60,
) -> list[Segment]:
    """Group speaker-labelled words into segments.

    A new segment starts at a speaker change, a pause longer than ``max_pause`` seconds,
    a sentence end once the segment has ``min_words_sentence`` words, or at ``max_words`` words.
    """
    segments: list[Segment] = []
    cur: list[Word] = []

    def flush() -> None:
        if not cur:
            return
        segments.append(Segment(
            id=f"{recording_id}-{len(segments):05d}",
            speaker=cur[0].speaker or "SPEAKER_00",
            start=round(cur[0].start, 3),
            end=round(max(w.end for w in cur), 3),
            text=join_words(cur),
            words=list(cur),
        ))
        cur.clear()

    for w in words:
        if cur:
            prev = cur[-1]
            if (
                w.speaker != prev.speaker
                or w.start - prev.end > max_pause
                or len(cur) >= max_words
                or (len(cur) >= min_words_sentence and prev.text.rstrip().endswith(SENTENCE_END))
            ):
                flush()
        cur.append(w)
    flush()
    return segments


def _ts(seconds: float, sep: str) -> str:
    ms = int(round(max(seconds, 0.0) * 1000))
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d}{sep}{ms:03d}"


def _name(speaker: str, names: dict[str, str] | None) -> str:
    return (names or {}).get(speaker, speaker)


def to_srt(t: Transcript, names: dict[str, str] | None = None) -> str:
    blocks = []
    for i, s in enumerate(t.segments, 1):
        end = max(s.end, s.start + 0.001)
        blocks.append(f"{i}\n{_ts(s.start, ',')} --> {_ts(end, ',')}\n{_name(s.speaker, names)}: {s.text}\n")
    return "\n".join(blocks)


def to_txt(t: Transcript, names: dict[str, str] | None = None) -> str:
    return "".join(f"[{_ts(s.start, '.')}] {_name(s.speaker, names)}: {s.text}\n" for s in t.segments)
