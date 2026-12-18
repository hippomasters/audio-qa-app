"""Verify the AI-drafted own questions against the AMI reference, then write
eval/questions/own_questions.jsonl and merge with the public set into
eval/questions/retrieval_dev.jsonl.

A question passes only when:
  - answerable: its quote is found in a reference segment within 60 s of the stated time
    (the gold span is that segment's start/end);
  - unanswerable: none of its `absent` terms occurs in the reference words of the recording
    (cross-meeting: of any recording).
The script exits non-zero when one check fails.
"""
from __future__ import annotations

import importlib.util
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "eval" / "data"
QDIR = ROOT / "eval" / "questions"
MEETINGS = ["EN2002a", "ES2004a", "IS1009a", "TS3003a"]
NOTE = "AI-drafted, needs Aditya spot-check"


def norm(text: str) -> str:
    text = text.lower().replace("_", " ").replace("-", " ")
    return " ".join(re.findall(r"[a-z0-9']+", text))


def load_drafts():
    spec = importlib.util.spec_from_file_location("own_drafts", QDIR / "own_drafts.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main() -> int:
    d = load_drafts()
    refs = {m: json.loads((DATA / m / "reference.json").read_text()) for m in MEETINGS}
    full = {m: " " + norm(" ".join(s["text"] for s in refs[m]["segments"])) + " " for m in MEETINGS}
    errors: list[str] = []

    def locate(m: str, quote: str, near: float):
        q = norm(quote)
        hits = [s for s in refs[m]["segments"]
                if abs((s["start"] + s["end"]) / 2 - near) <= 60 + (s["end"] - s["start"]) / 2 and q in norm(s["text"])]
        return hits[0] if hits else None

    def absent(terms, meetings):
        bad = [t for t in terms for m in meetings if f" {norm(t)}" in full[m]]
        return bad

    rows = []
    counter: dict[str, int] = {}

    def nid(prefix):
        counter[prefix] = counter.get(prefix, 0) + 1
        return f"own-{prefix}-{counter[prefix]:02d}"

    for m, q, quote, near, ans in d.ANSWERABLE:
        seg = locate(m, quote, near)
        if not seg:
            errors.append(f"NOT FOUND {m} {near}: {quote}")
            continue
        rows.append({"id": nid(m), "source": "own", "meetings": [m], "cross": False, "question": q, "answerable": True,
                     "answer": ans, "gold": {m: [[seg["start"], seg["end"]]]}, "gold_total_s": round(seg["end"] - seg["start"], 1),
                     "evidence": {m: {"quote": quote, "segment_id": seg["id"], "speaker": seg["speaker"], "reference_text": seg["text"]}},
                     "aligned": True, "query_type": "specific", "status": NOTE})
    for m, q, terms in d.UNANSWERABLE:
        bad = absent(terms, [m])
        if bad:
            errors.append(f"UNANSWERABLE NOT ABSENT {m}: {q} -> {bad}")
            continue
        rows.append({"id": nid(m), "source": "own", "meetings": [m], "cross": False, "question": q, "answerable": False,
                     "answer": None, "gold": {}, "gold_total_s": 0.0, "absent_terms_checked": terms, "aligned": True,
                     "query_type": "unanswerable", "status": NOTE})
    for q, parts, ans in d.CROSS:
        gold, ev = {}, {}
        ok = True
        for m, quote, near in parts:
            seg = locate(m, quote, near)
            if not seg:
                errors.append(f"NOT FOUND {m} {near}: {quote}")
                ok = False
                continue
            gold.setdefault(m, []).append([seg["start"], seg["end"]])
            ev[m] = {"quote": quote, "segment_id": seg["id"], "speaker": seg["speaker"], "reference_text": seg["text"]}
        if ok:
            rows.append({"id": nid("cross"), "source": "own", "meetings": MEETINGS, "cross": True, "question": q, "answerable": True,
                         "answer": ans, "gold": gold, "gold_total_s": round(sum(e - s for v in gold.values() for s, e in v), 1),
                         "evidence": ev, "aligned": True, "query_type": "cross", "status": NOTE})
    for q, terms in d.CROSS_UNANSWERABLE:
        bad = absent(terms, MEETINGS)
        if bad:
            errors.append(f"CROSS UNANSWERABLE NOT ABSENT: {q} -> {bad}")
            continue
        rows.append({"id": nid("cross"), "source": "own", "meetings": MEETINGS, "cross": True, "question": q, "answerable": False,
                     "answer": None, "gold": {}, "gold_total_s": 0.0, "absent_terms_checked": terms, "aligned": True,
                     "query_type": "cross_unanswerable", "status": NOTE})

    (QDIR / "own_questions.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    pub = [json.loads(l) for l in (QDIR / "public_questions.jsonl").read_text().splitlines()]
    for r in pub:
        r.setdefault("cross", False)
    (QDIR / "retrieval_dev.jsonl").write_text("".join(json.dumps(r) + "\n" for r in pub + rows))

    per = {}
    for r in rows:
        k = r["meetings"][0] if not r["cross"] else "cross"
        p = per.setdefault(k, {"answerable": 0, "unanswerable": 0})
        p["answerable" if r["answerable"] else "unanswerable"] += 1
    print("own questions kept:", len(rows), per)
    print("public:", len(pub), "total:", len(pub) + len(rows))
    for e in errors:
        print("ERROR", e)
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
