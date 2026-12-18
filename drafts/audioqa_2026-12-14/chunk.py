"""Stage 5: speaker-turn-aware retrieval chunks (~80-150 words) with one-segment overlap.

Small chunks keep the right passage near the top of the ranking (the old app used
whole-transcript-sized chunks and top-2, so the right one was often 3rd). Each chunk
records its segment ids, exact start/end, speakers and recording, so a citation can
point at a precise time range.
"""

from __future__ import annotations


def fmt_time(t: float) -> str:
    t = int(t)
    return f"{t // 3600:d}:{t % 3600 // 60:02d}:{t % 60:02d}" if t >= 3600 else f"{t // 60:02d}:{t % 60:02d}"


def render(segments: list[dict], names: dict[str, str] | None = None) -> str:
    """Render segments as ``Speaker: text`` lines, merging consecutive same-speaker lines."""
    names = names or {}
    lines: list[list[str]] = []
    for s in segments:
        who = names.get(s["speaker"], s["speaker"])
        if lines and lines[-1][0] == who:
            lines[-1][1] += " " + s["text"]
        else:
            lines.append([who, s["text"]])
    return "\n".join(f"{who}: {text}" for who, text in lines)


def chunk_segments(
    segments: list[dict],
    recording_id: str,
    min_words: int = 80,
    max_words: int = 150,
    overlap_segments: int = 1,
    max_overlap_words: int = 40,
) -> list[dict]:
    """Return chunks ``{'chunk_id','recording_id','idx','start','end','speakers','segment_ids','text'}``."""
    chunks: list[dict] = []
    i, n = 0, len(segments)
    while i < n:
        group = [segments[i]]
        words = len(segments[i]["text"].split())
        j = i + 1
        while j < n:
            seg_words = len(segments[j]["text"].split())
            if words + seg_words > max_words:
                break
            # Prefer to end a chunk at a speaker change once it is long enough.
            if words >= min_words and segments[j]["speaker"] != segments[j - 1]["speaker"]:
                break
            group.append(segments[j])
            words += seg_words
            j += 1
        idx = len(chunks)
        chunks.append({
            "chunk_id": f"{recording_id}-c{idx:04d}",
            "recording_id": recording_id,
            "idx": idx,
            "start": float(group[0]["start"]),
            "end": float(max(s["end"] for s in group)),
            "speakers": sorted({s["speaker"] for s in group}),
            "segment_ids": [s["id"] for s in group],
            "text": render(group),
        })
        if j >= n:
            break
        # Overlap: restart from the last segment(s) of this chunk when they are short.
        back = 0
        for k in range(1, overlap_segments + 1):
            if j - k > i and len(segments[j - k]["text"].split()) <= max_overlap_words:
                back = k
            else:
                break
        i = j - back
    return chunks


__all__ = ["chunk_segments", "fmt_time", "render"]
