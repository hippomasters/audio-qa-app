"""Independent audit of the 210 AI-drafted questions (own items of test_v1.jsonl).

Commands (repo root):
  packets            build one prompt per own question -> eval/questions/audit/work/packets.jsonl (+ dataset files)
  ingest <jsonl>...  merge reviewer outputs into eval/questions/audit/<reviewer>.jsonl
  report             agreement statistics, disagreements -> eval/questions/audit/agreement.json, DISAGREEMENTS.md
  build              corrected set eval/questions/test_v2.jsonl (+ audit/decisions.json, audit/disputed.md)

Reviewers are LLMs of other families than the drafter (Claude). No secret is read or written here.
"""
from __future__ import annotations

import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "eval" / "data"
QDIR = ROOT / "eval" / "questions"
AUD = QDIR / "audit"
WORK = AUD / "work"
ITEMS = ["a", "b", "c", "d", "e", "f"]

RUBRIC = """Rubric (one verdict per item: "pass", "fail" or "na"):
a  CLEAR_ANSWERABLE: The question is clear, and it can be answered only from the meeting recordings (no outside knowledge needed). For an unanswerable item: the question is clear and plausible for these meetings.
b  GOLD_SUPPORTED: Every claim in the gold answer is supported by the transcript at the evidence places, and the answer does not overstate (a proposal is not a decision; one speaker is not the whole group; no agreement or disagreement claimed without words that show it). "na" for unanswerable items.
c  EVIDENCE_SPANS: The listed evidence places (segments) are the right places and are complete: every place that the answer needs is listed, and each listed place supports a part of the answer. "na" for unanswerable items.
d  ROLES: Every speaker or role claim in the question and answer matches the AMI role labels in the transcript (PM, UI, ME, ID). In EN meetings there are no role labels: any role or name claim fails. "na" if the question and answer make no speaker or role claim.
e  UNANSWERABLE_TRUE: Only for unanswerable items: the transcripts you were given truly do not contain the answer (read all of it, also the extra library passages). "fail" if the answer, or a good part of it, is present. "na" for answerable items.
f  CROSS_COMPLETE: Only for cross items: the answer is complete across the library: the listed places in all listed meetings are needed, and the extra library passages show no other meeting that changes or extends the answer. "na" for non-cross items.
"""

INSTR = """You are an independent expert auditor of an evaluation question set for a question answering system over meeting recordings (AMI meeting corpus, transcripts below). A different AI model drafted the question. You did not write it. Check it strictly and do not trust the drafter's notes. Use only the transcript text.

""" + RUBRIC + """
Overall verdict: "accept" (all applicable items pass), "fixable" (a clear fix exists that you can support with transcript text) or "reject" (not fixable from the transcripts).
If you say "fixable", give a fix. The fix may contain: "question" (new text), "answer" (new text, only claims that the transcript supports, 1-4 short sentences, say "the Industrial Designer" etc. for roles, never gender), "add_quotes" (a list of {"meeting","segment_id","text"} where text is copied word for word from that one segment, at least 4 words), "remove_segment_ids" (list of segment ids to drop from the evidence). Never invent evidence.

Answer with ONE JSON object and nothing else:
{"id": "<item id>",
 "verdicts": {"a": {"v": "pass|fail|na", "reason": "<one or two sentences>"}, "b": {...}, "c": {...}, "d": {...}, "e": {...}, "f": {...}},
 "overall": "accept|fixable|reject",
 "fix": null or {"question": "...", "answer": "...", "add_quotes": [...], "remove_segment_ids": [...]},
 "summary": "<one sentence>"}
"""


def norm_tokens(t: str) -> list[str]:
    return re.findall(r"[a-z0-9']+", t.lower())


def load_refs() -> dict[str, dict]:
    lib = json.loads((DATA / "library.json").read_text())["meetings"]
    return {m["id"]: json.loads((DATA / m["id"] / "reference.json").read_text()) for m in lib}


def render(mid: str, ref: dict, lo: int = 0, hi: int | None = None) -> str:
    segs = ref["segments"][lo:hi]
    return "\n".join(f"[{s['id'].split('-')[-1]} {s['start']:.1f}s {s['speaker']}({s.get('role') or '-'})] {s['text']}" for s in segs)


def speakers_line(ref: dict) -> str:
    return ", ".join(f"{k}={v.get('role') or 'no role label'}" for k, v in sorted(ref["speakers"].items()))


class Bm25:
    """Plain BM25 over windows of segments of the whole library."""

    def __init__(self, refs: dict[str, dict], win: int = 14, stride: int = 7) -> None:
        self.docs: list[tuple[str, int, int]] = []
        toks: list[list[str]] = []
        for mid, r in refs.items():
            n = len(r["segments"])
            for lo in range(0, max(n - 1, 1), stride):
                hi = min(lo + win, n)
                self.docs.append((mid, lo, hi))
                toks.append(norm_tokens(" ".join(s["text"] for s in r["segments"][lo:hi])))
        self.tf = [Counter(t) for t in toks]
        self.len = [len(t) for t in toks]
        self.avg = sum(self.len) / len(self.len)
        df: Counter = Counter()
        for c in self.tf:
            df.update(c.keys())
        n = len(self.tf)
        self.idf = {w: math.log(1 + (n - d + 0.5) / (d + 0.5)) for w, d in df.items()}

    def top(self, query: str, k: int, exclude: set[str]) -> list[tuple[str, int, int]]:
        q = [w for w in set(norm_tokens(query)) if w in self.idf and self.idf[w] > 1.5]
        scored = []
        for i, (c, L) in enumerate(zip(self.tf, self.len)):
            if self.docs[i][0] in exclude:
                continue
            s = 0.0
            for w in q:
                f = c.get(w, 0)
                if f:
                    s += self.idf[w] * f * 2.2 / (f + 1.2 * (0.25 + 0.75 * L / self.avg))
            if s > 0:
                scored.append((s, i))
        scored.sort(reverse=True)
        out, used = [], set()
        for _, i in scored:  # skip windows that overlap a chosen one
            mid, lo, hi = self.docs[i]
            if any(m == mid and lo < h and l < hi for m, l, h in out):
                continue
            out.append(self.docs[i])
            if len(out) == k:
                break
        return out


def own_items() -> list[dict]:
    rows = [json.loads(l) for l in (QDIR / "test_v1.jsonl").read_text().splitlines()]
    return [r for r in rows if r["source"] == "own"]


def make_prompt(it: dict, refs: dict[str, dict], bm: Bm25) -> str:
    unans = not it["answerable"]
    full = list(it["meetings"])
    exclude = set(full)
    parts = [INSTR, f"\n===== ITEM {it['id']} (type: {it['type']}) =====\nQuestion: {it['question']}\n"]
    if unans:
        parts.append("Gold: UNANSWERABLE (the drafter says the recordings do not answer it).\n")
        parts.append(f"Drafter note: {it.get('note')}\nTerms checked as absent from all 60 transcripts by script: {it.get('absent_terms_checked')}\n")
    else:
        parts.append(f"Gold answer: {it['answer']}\nRoles named in the answer (drafter): {it.get('roles_in_answer')}\n")
        parts.append("Evidence places (drafter; quotes found by script in one segment each):\n")
        for pl in it["places"]:
            parts.append(f"- place '{pl['label']}' in {pl['meeting']}, span {pl['span'][0]}-{pl['span'][1]} s\n")
            for q in pl["quotes"]:
                parts.append(f"    segment {q['segment_id']} speaker {q['speaker']}({q['role'] or '-'}) {q['start']}-{q['end']} s, quoted words: \"{q['text']}\"\n")
    for mid in full:
        r = refs[mid]
        parts.append(f"\n----- FULL TRANSCRIPT {mid} (speaker letters: {speakers_line(r)}). Line format: [segment-number time speaker(role)] text. Segment id = {mid}-<number>. -----\n{render(mid, r)}\n")
    if not full:
        parts.append("\n(No single meeting is listed for this item: it is a cross-recording question. Use the library passages below.)\n")
    if unans or it["cross"]:
        q = it["question"] + (" " + it["answer"] if it.get("answer") else "")
        k = 12 if len(full) else 24
        wins = bm.top(q, k, exclude)
        parts.append("\n----- EXTRA LIBRARY PASSAGES from other meetings (BM25 retrieval over all 60 transcripts; these are NOT the full meetings. Use them to check item e or f) -----\n")
        for mid, lo, hi in wins:
            parts.append(f"\n[{mid}, segments {lo}-{hi - 1}; speakers: {speakers_line(refs[mid])}]\n{render(mid, refs[mid], lo, hi)}\n")
    parts.append("\nNow audit this item. Output the JSON object only.\n")
    return "".join(parts)


def cmd_packets() -> None:
    refs = load_refs()
    bm = Bm25(refs)
    WORK.mkdir(parents=True, exist_ok=True)
    out = []
    for it in own_items():
        out.append({"id": it["id"], "type": it["type"], "prompt": make_prompt(it, refs, bm)})
    with (WORK / "packets.jsonl").open("w") as f:
        for r in out:
            f.write(json.dumps(r) + "\n")
    sizes = [len(r["prompt"]) for r in out]
    print(len(out), "packets; chars min/mean/max", min(sizes), sum(sizes) // len(sizes), max(sizes), "approx tokens total", sum(sizes) // 4)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "packets":
        cmd_packets()
    else:
        print(__doc__)
