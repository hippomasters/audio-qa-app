"""Chunkers: turn a speaker-aligned transcript into retrievable chunks.

Three designs (docs/archive/RETRIEVAL_OPTIONS.md section 3):
  - segment_chunks      one chunk per diarization segment
  - turn_window_chunks  consecutive speaker turns up to a word limit, with turn overlap
  - fixed_window_chunks fixed number of words, with word overlap

Every chunk keeps its turns (speaker, start, end, text, segment id) so that a
citation can point at the exact turn inside the chunk.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Chunk:
    recording_id: str
    ordinal: int
    start: float
    end: float
    text: str
    turns: list[dict] = field(default_factory=list)  # {speaker,start,end,text,segment_id}

    @property
    def id(self) -> str:
        return f"{self.recording_id}#{self.ordinal:05d}"

    @property
    def n_words(self) -> int:
        return len(self.text.split())

    @property
    def speakers(self) -> list[str]:
        out: list[str] = []
        for t in self.turns:
            if t["speaker"] not in out:
                out.append(t["speaker"])
        return out


def _seg_get(seg, key):
    return seg[key] if isinstance(seg, dict) else getattr(seg, key)


def _norm_segments(segments) -> list[dict]:
    out = []
    for s in segments:
        text = " ".join(str(_seg_get(s, "text")).split())
        if not text:
            continue
        words = _seg_get(s, "words") if (isinstance(s, dict) and "words" in s) or hasattr(s, "words") else []
        out.append({
            "segment_id": _seg_get(s, "id") if (isinstance(s, dict) and "id" in s) or hasattr(s, "id") else None,
            "speaker": _seg_get(s, "speaker"), "start": float(_seg_get(s, "start")), "end": float(_seg_get(s, "end")),
            "text": text, "words": [w if isinstance(w, dict) else {"text": w.text, "start": w.start, "end": w.end, "speaker": w.speaker}
                                    for w in (words or [])],
        })
    out.sort(key=lambda d: (d["start"], d["end"]))
    return out


def _turn_of(seg: dict) -> dict:
    return {"speaker": seg["speaker"], "start": seg["start"], "end": seg["end"], "text": seg["text"], "segment_id": seg["segment_id"]}


def segment_chunks(segments, recording_id: str) -> list[Chunk]:
    """Design A: one chunk per segment."""
    return [Chunk(recording_id, i, s["start"], s["end"], s["text"], [_turn_of(s)]) for i, s in enumerate(_norm_segments(segments))]


def merge_turns(segments, max_gap_s: float | None = None) -> list[dict]:
    """Merge consecutive segments of one speaker into turns."""
    turns: list[dict] = []
    for s in _norm_segments(segments):
        t = _turn_of(s)
        if turns and turns[-1]["speaker"] == t["speaker"] and (max_gap_s is None or t["start"] - turns[-1]["end"] <= max_gap_s):
            turns[-1]["text"] += " " + t["text"]
            turns[-1]["end"] = max(turns[-1]["end"], t["end"])
        else:
            turns.append(t)
    return turns


def turn_window_chunks(segments, recording_id: str, max_words: int = 200, overlap_turns: int = 1,
                       max_gap_s: float | None = None) -> list[Chunk]:
    """Design B: consecutive turns up to `max_words`; the next chunk repeats the last `overlap_turns` turns."""
    if max_words < 1 or overlap_turns < 0:
        raise ValueError("max_words must be >= 1 and overlap_turns >= 0")
    turns = merge_turns(segments, max_gap_s)
    chunks: list[Chunk] = []
    i = 0
    while i < len(turns):
        j, words = i, 0
        while j < len(turns) and (j == i or words + len(turns[j]["text"].split()) <= max_words):
            words += len(turns[j]["text"].split())
            j += 1
        group = turns[i:j]
        chunks.append(Chunk(recording_id, len(chunks), group[0]["start"], max(t["end"] for t in group),
                            " ".join(t["text"] for t in group), [dict(t) for t in group]))
        if j >= len(turns):
            break
        i = max(i + 1, j - overlap_turns)
    return chunks


def _flat_words(segments) -> list[dict]:
    out = []
    for s in _norm_segments(segments):
        if s["words"]:
            for w in s["words"]:
                if str(w["text"]).strip():
                    out.append({"text": str(w["text"]).strip(), "start": float(w["start"]), "end": float(w["end"]),
                                "speaker": s["speaker"], "segment_id": s["segment_id"]})
        else:  # no word times: spread the words evenly over the segment
            toks = s["text"].split()
            step = (s["end"] - s["start"]) / max(len(toks), 1)
            for k, tok in enumerate(toks):
                out.append({"text": tok, "start": s["start"] + k * step, "end": s["start"] + (k + 1) * step,
                            "speaker": s["speaker"], "segment_id": s["segment_id"]})
    return out


def fixed_window_chunks(segments, recording_id: str, window_words: int = 150, overlap_words: int = 30) -> list[Chunk]:
    """Design C: windows of `window_words` words; the next window starts `window_words - overlap_words` later."""
    if window_words < 1 or not 0 <= overlap_words < window_words:
        raise ValueError("need window_words >= 1 and 0 <= overlap_words < window_words")
    words = _flat_words(segments)
    step = window_words - overlap_words
    chunks: list[Chunk] = []
    for a in range(0, len(words), step):
        win = words[a : a + window_words]
        if not win:
            break
        turns: list[dict] = []
        for w in win:  # speaker runs inside the window keep the citation exact
            if turns and turns[-1]["speaker"] == w["speaker"] and turns[-1]["segment_id"] == w["segment_id"]:
                turns[-1]["text"] += " " + w["text"]
                turns[-1]["end"] = w["end"]
            else:
                turns.append({"speaker": w["speaker"], "start": w["start"], "end": w["end"], "text": w["text"], "segment_id": w["segment_id"]})
        chunks.append(Chunk(recording_id, len(chunks), win[0]["start"], win[-1]["end"], " ".join(w["text"] for w in win), turns))
        if a + window_words >= len(words):
            break
    return chunks


def with_header(chunk: Chunk, recording_name: str) -> str:
    """Optional context header (design D) for the text that is embedded and indexed."""
    def mmss(t: float) -> str:
        return f"{int(t // 60):02d}:{int(t % 60):02d}"
    return f"Recording: {recording_name}\nTime: {mmss(chunk.start)}-{mmss(chunk.end)}\nSpeakers: {', '.join(chunk.speakers)}\n{chunk.text}"


CHUNKERS = {
    "segment": lambda segs, rid: segment_chunks(segs, rid),
    "turn50_o1": lambda segs, rid: turn_window_chunks(segs, rid, 50, 1),
    "turn100_o1": lambda segs, rid: turn_window_chunks(segs, rid, 100, 1),
    "turn250_o2": lambda segs, rid: turn_window_chunks(segs, rid, 250, 2),
    "turn500_o2": lambda segs, rid: turn_window_chunks(segs, rid, 500, 2),
    "fixed50_o10": lambda segs, rid: fixed_window_chunks(segs, rid, 50, 10),
    "fixed100_o25": lambda segs, rid: fixed_window_chunks(segs, rid, 100, 25),
    "fixed250_o50": lambda segs, rid: fixed_window_chunks(segs, rid, 250, 50),
    "fixed500_o100": lambda segs, rid: fixed_window_chunks(segs, rid, 500, 100),
}
HEADER_VARIANTS = ("turn100_o1", "turn250_o2", "fixed100_o25")  # also tested with the context header (design D), name + "+hdr"
