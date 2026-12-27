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
LINK = re.compile(r"\x02([^/\x02\x03]+)/([^\x02\x03]+)\x03")
LINK_MARKS = {2: None, 3: None}
OPENS_A_QUESTION = re.compile(r"(?:^|(?<=[.!?]\s))(?:Will|May|Can|Do)\b[^.!?]*\?")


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


def link_speakers(text: str, labels: dict[str, dict[str, str]]) -> str:
    text = text.translate(LINK_MARKS)
    holders: dict[str, list[str]] = {}
    for recording_id, named in labels.items():
        for speaker, label in named.items():
            holders.setdefault(label.casefold(), []).append(f"\x02{recording_id}/{speaker}\x03")
    known = sorted({label for named in labels.values() for label in named.values()}, key=len, reverse=True)
    if not known:
        return text
    openings = {m.start() for m in OPENS_A_QUESTION.finditer(text)}
    wanted = "|".join(f"(?i:{re.escape(k)})" if UNNAMED.fullmatch(k) else re.escape(k) for k in known)

    def link(match: re.Match) -> str:
        found = holders[match[0].casefold()]
        return found[0] if len(found) == 1 and match.start() not in openings else match[0]

    return re.sub(rf"(?<!\w)(?:{wanted})(?!\w)", link, text)


def show_speakers(db: Database, items: list[dict], *fields: str) -> list[dict]:
    linked = {m[0] for item in items for f in fields for m in LINK.findall(item[f] or "")}
    if linked:
        labels = library_labels(db, linked)
        for item in items:
            for f in fields:
                item[f] = item[f] and LINK.sub(lambda m: labels[m[1]].get(m[2], "Speaker"), item[f])
    return items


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
