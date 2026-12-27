"""What the answer model reads: a readable, speaker-labelled transcript in small numbered blocks.

If the selected recordings fit in the token budget, the model reads all of them. If not, it reads the best
passages of the search, in time order. A citation is the number of a block (about 100 words).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from .retrieval.store import Hit

BLOCK_WORDS = 110
MAX_GAP_S = 1.0
BACKCHANNEL = frozenset("yeah yep yes okay ok mm mhm hmm hm um uh right sure alright oh ah er no nope cool good".split())


@dataclass
class Block:
    recording_id: str
    start: float
    end: float
    text: str
    turns: list[dict] = field(default_factory=list)


def _words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9']+", text.lower())


def _merge(turns: list[dict]) -> list[dict]:
    out: list[dict] = []
    for t in turns:
        if out and out[-1]["speaker"] == t["speaker"]:
            out[-1]["text"] += " " + t["text"]
            out[-1]["end"] = max(out[-1]["end"], t["end"])
        else:
            out.append(dict(t))
    return out


def _return_sentence_ends(turns: list[dict]) -> list[dict]:
    """Speaker changes are often one or two words late: "the size of the" / "control. Can I ask something?".

    When a turn stops inside a sentence and the next turn starts with the last one to three words of that
    sentence, these words go back to the first speaker.
    """
    out: list[dict] = []
    for t in turns:
        if out and out[-1]["text"].rstrip()[-1] not in ".?!" and t["start"] - out[-1]["end"] <= MAX_GAP_S:
            m = re.match(r"([a-z][^\s.?!]*(?:\s+[^\s.?!]+){0,2}[.?!])(?:\s+|$)", t["text"])
            if m and not all(w in BACKCHANNEL for w in _words(m.group(1))):
                out[-1] = {**out[-1], "text": f"{out[-1]['text']} {m.group(1)}"}
                rest = t["text"][m.end():].strip()
                if not rest:
                    continue
                t = {**t, "text": rest}
        out.append(t)
    return _merge(out)


def readable_turns(turns: list[dict]) -> list[dict]:
    """Merge turns of one speaker, repair words that went to the wrong speaker, drop listener sounds.

    A turn of one or two words inside the sentence of another speaker, without a pause, belongs to that sentence.
    Listener sounds ("mm-hmm", "yeah") stay when they follow a question, because they can be the answer.
    """
    turns = _merge(sorted((t for t in turns if t["text"].strip()), key=lambda t: (t["start"], t["end"])))
    kept: list[dict] = []
    for i, t in enumerate(turns):
        words = _words(t["text"])
        before = turns[i - 1] if i else None
        after = turns[i + 1] if i + 1 < len(turns) else None
        if before and len(words) <= 3 and all(w in BACKCHANNEL for w in words) and not before["text"].rstrip().endswith("?"):
            continue
        if (before and after and len(words) <= 2 and before["speaker"] == after["speaker"]
                and before["text"].rstrip()[-1] not in ".?!" and t["start"] - before["end"] <= MAX_GAP_S
                and after["start"] - t["end"] <= MAX_GAP_S):
            t = {**t, "speaker": before["speaker"]}
        kept.append(t)
    return _return_sentence_ends(_merge(kept))


def _sentences(turn: dict, max_words: int) -> list[dict]:
    """Cut a long turn at sentence ends. Times inside the turn follow the share of the text."""
    parts, cur = [], ""
    for s in re.split(r"(?<=[.?!])\s+", turn["text"]):
        if cur and len(cur.split()) + len(s.split()) > max_words:
            parts.append(cur)
            cur = s
        else:
            cur = f"{cur} {s}".strip()
    parts.append(cur)
    total, done, out = max(len(turn["text"]), 1), 0, []
    span = turn["end"] - turn["start"]
    for p in parts:
        out.append({**turn, "text": p, "start": turn["start"] + span * done / total,
                    "end": turn["start"] + span * min(1.0, (done + len(p)) / total)})
        done += len(p) + 1
    return out


def speaker_name(speaker: str, names: dict[str, str] | None = None) -> str:
    if names and speaker in names:
        return names[speaker]
    m = re.fullmatch(r"SPEAKER_(\d+)", speaker)
    return f"Speaker {int(m.group(1)) + 1}" if m else speaker


def line_label(speaker: str, names: dict[str, str] | None = None) -> str:
    return " ".join(speaker_name(speaker, names).split())


def speaker_lines(turns: list[dict], names: dict[str, str] | None = None) -> str:
    """One line for each speaker change: "Asha: Twenty five euros." """
    return "\n".join(f"{line_label(t['speaker'], names)}: {t['text']}"
                     for t in _merge([t for t in turns if t["text"].strip()]))


def make_blocks(turns: list[dict], recording_id: str, max_words: int = BLOCK_WORDS, names: dict[str, str] | None = None) -> list[Block]:
    pieces = [p for t in readable_turns(turns) for p in _sentences(t, max_words)]
    groups: list[list[dict]] = []
    size = 0
    for p in pieces:
        n = len(p["text"].split())
        if groups and size + n <= max_words:
            groups[-1].append(p)
            size += n
        else:
            groups.append([p])
            size = n
    return [Block(recording_id, g[0]["start"], max(t["end"] for t in g),
                  speaker_lines(g, names), g) for g in groups]


def estimate_tokens(text: str) -> int:
    return int(len(text) / 3.6) + 1


def unique_turns(hits: list[Hit]) -> list[dict]:
    """Turns of several passages in time order, without the turns that overlapping passages repeat."""
    seen: dict[tuple, dict] = {}
    for h in hits:
        for t in h.turns:
            seen.setdefault((t["start"], t["speaker"], t["text"][:40]), t)
    return sorted(seen.values(), key=lambda t: t["start"])


def blocks_from_hits(hits: list[Hit], max_words: int = BLOCK_WORDS, names: dict[str, dict[str, str]] | None = None) -> list[Block]:
    by_rec: dict[str, list[Hit]] = {}
    for h in hits:
        by_rec.setdefault(h.recording_id, []).append(h)
    out: list[Block] = []
    for rid, hs in by_rec.items():
        runs: list[list[Hit]] = []
        for h in sorted(hs, key=lambda h: h.start):
            if runs and h.start <= max(x.end for x in runs[-1]):
                runs[-1].append(h)
            else:
                runs.append([h])
        for run in runs:
            out += make_blocks(unique_turns(run), rid, max_words, (names or {}).get(rid))
    return out


def fit_passages(hits: list[Hit], budget: int, names: dict[str, dict[str, str]] | None = None) -> list[Block]:
    """The best passages, in rank order, until the token budget is full.

    An empty result would look like "not in the recording", so a first passage that does not fit is an error.
    `turn_window_chunks` makes no such passage. An index from before that rule can have one: index the recording again.
    """
    best: list[Block] = []
    for k in range(1, len(hits) + 1):
        blocks = blocks_from_hits(hits[:k], names=names)
        if estimate_tokens(render(blocks)) > budget:
            break
        best = blocks
    if hits and not best:
        raise ValueError(f"passage {hits[0].chunk_id} is longer than the budget of {budget} tokens: index the recording again")
    return best


def fmt_time(s: float) -> str:
    s = int(s)
    return f"{s // 3600:d}:{s % 3600 // 60:02d}:{s % 60:02d}" if s >= 3600 else f"{s // 60:d}:{s % 60:02d}"


def render(blocks: list[Block], recording_names: dict[str, str] | None = None) -> str:
    out, last = [], None
    many = len({b.recording_id for b in blocks}) > 1
    for i, b in enumerate(blocks, 1):
        if many and b.recording_id != last:
            out.append(f"=== Recording: {(recording_names or {}).get(b.recording_id, b.recording_id)} ===")
            last = b.recording_id
        out.append(f"[{i}] {fmt_time(b.start)}\n{b.text}")
    return "\n\n".join(out)