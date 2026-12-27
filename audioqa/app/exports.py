from __future__ import annotations

import io
import re
import wave
from collections.abc import Iterable
from pathlib import Path

from audioqa.answer import fmt_time
from audioqa.transcript import Transcript

from .database import Database

FORMATS = {"txt": "text/plain", "srt": "application/x-subrip", "md": "text/markdown"}
UNNAMED = re.compile(r"\bSpeaker (\d{1,3})\b", re.IGNORECASE)


def labels_of(speakers: Iterable[str], names: dict[str, str]) -> dict[str, str]:
    return {s: names.get(s) or f"Speaker {i}" for i, s in enumerate(sorted(speakers), start=1)}


def library_labels(db: Database, recording_ids: Iterable[str]) -> dict[str, dict[str, str]]:
    speakers = db.speakers()
    return {i: labels_of(speakers.get(i, []), db.speaker_names(i)) for i in recording_ids}


def speaker_labels(transcript: Transcript, names: dict[str, str]) -> dict[str, str]:
    return labels_of(transcript.speakers, names)


def with_names(text: str, labels: dict[str, str]) -> str:
    shown = list(labels.values())

    def name(match: re.Match) -> str:
        number = int(match[1])
        return shown[number - 1] if 0 < number <= len(shown) else match[0]

    return UNNAMED.sub(name, text)


def notes_as_markdown(name: str, notes: list[dict], labels: dict[str, str]) -> str:
    parts = [f"# {name}\n"]
    for note in notes:
        times = ", ".join(fmt_time(c["start"]) for c in note["clips"])
        if note["question"]:
            parts.append(f"## {note['question']}\n\n{note['text']}\n\n" + (f"Sources: {times}\n" if times else ""))
        else:
            quote = "\n".join(f"> {line}" for line in note["text"].splitlines())
            parts.append(f"{quote}\n>\n> {labels.get(note['speaker'], 'Speaker')}, {times}\n")
    return "\n".join(parts)


def export(kind: str, name: str, transcript: Transcript, names: dict[str, str], notes: list[dict]) -> str:
    labels = speaker_labels(transcript, names)
    if kind == "md":
        return notes_as_markdown(name, notes, labels)
    return transcript.to_srt(labels) if kind == "srt" else transcript.to_txt(labels)


def clip(path: Path, start: float, end: float) -> bytes:
    out = io.BytesIO()
    with wave.open(str(path), "rb") as source, wave.open(out, "wb") as target:
        rate, total = source.getframerate(), source.getnframes()
        first = min(max(int(start * rate), 0), total)
        source.setpos(first)
        target.setparams(source.getparams())
        target.writeframes(source.readframes(min(max(int(end * rate), first), total) - first))
    return out.getvalue()
