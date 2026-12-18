"""Build the public part of eval/questions/retrieval_dev.jsonl.

Input : QMSum (MIT) and MISeD questions for ES2004a, IS1009a, TS3003a;
        AMI reference words with times (eval/data/<id>/reference.json).
Output: eval/questions/public_questions.jsonl and eval/questions/public_alignment.json.

Neither set has times. Each public transcript segment is aligned to the AMI
reference words of the same speaker role (monotone pointer, difflib).
A gold span becomes a list of (start, end) times in seconds.
"""
from __future__ import annotations

import difflib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "eval" / "data"
RAW = DATA / "raw"
OUT = ROOT / "eval" / "questions"
MEETINGS = ["ES2004a", "IS1009a", "TS3003a"]
ROLE = {
    "Project Manager": "PM",
    "User Interface": "UI",
    "Marketing": "ME",
    "Industrial Designer": "ID",
}
MIN_MATCH = 0.5  # share of segment tokens that must match to call a segment aligned


def tokens(text: str) -> list[str]:
    text = re.sub(r"\{[^}]*\}", " ", text.lower())
    text = text.replace("-", " ")
    return re.findall(r"[a-z0-9']+", text)


def role_streams(meeting: str) -> dict[str, list[tuple[str, float, float]]]:
    ref = json.loads((DATA / meeting / "reference.json").read_text())
    role_of = {k: v["role"] for k, v in ref["speakers"].items()}
    streams: dict[str, list] = {}
    for w in sorted(ref["words"], key=lambda w: (w["s"], w["e"])):
        for tok in tokens(w["w"]):
            streams.setdefault(role_of[w["spk"]], []).append((tok, w["s"], w["e"]))
    return streams


def align_segments(meeting: str, segs: list[dict]) -> list[dict | None]:
    """segs: [{'speaker': role name, 'text': str}] -> per segment {'start','end','frac'} or None."""
    streams = role_streams(meeting)
    ptr = {r: 0 for r in streams}
    out: list[dict | None] = []
    for seg in segs:
        role = ROLE.get(seg["speaker"])
        toks = tokens(seg["text"])
        if role is None or role not in streams or not toks:
            out.append(None)
            continue
        stream = streams[role]
        res = None
        for look in (3 * len(toks) + 60, 4 * len(toks) + 600):
            win = stream[ptr[role] : ptr[role] + look]
            sm = difflib.SequenceMatcher(None, toks, [w[0] for w in win], autojunk=False)
            blocks = [b for b in sm.get_matching_blocks() if b.size]
            matched = sum(b.size for b in blocks)
            need = len(toks) if len(toks) < 3 else MIN_MATCH * len(toks)
            if blocks and matched >= need:
                first, last = blocks[0].b, blocks[-1].b + blocks[-1].size - 1
                res = {
                    "start": win[first][1],
                    "end": win[last][2],
                    "frac": round(matched / len(toks), 3),
                    "ntok": len(toks),
                }
                ptr[role] += last + 1
                break
        out.append(res)
    return out


def merge(intervals: list[tuple[float, float]], gap: float = 2.0) -> list[list[float]]:
    out: list[list[float]] = []
    for s, e in sorted(intervals):
        if out and s - out[-1][1] <= gap:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return [[round(s, 2), round(e, 2)] for s, e in out]


def span_times(ranges: list[tuple[int, int]], aligned: list[dict | None], segs: list[dict]):
    """Return (intervals, share of tokens aligned) for index ranges (inclusive)."""
    ivs, tot, ok = [], 0, 0
    for a, b in ranges:
        for i in range(a, min(b, len(segs) - 1) + 1):
            n = len(tokens(segs[i]["text"]))
            tot += n
            if aligned[i]:
                ok += n
                ivs.append((aligned[i]["start"], aligned[i]["end"]))
    return merge(ivs), (ok / tot if tot else 0.0)


def build(meetings: list[str] | None = None) -> tuple[list[dict], dict]:
    MEETINGS = meetings or globals()["MEETINGS"]
    rows: list[dict] = []
    stats: dict = {"meetings": {}}
    misd = {}
    for split in ("test", "train", "validation"):
        for line in (RAW / "misd/repo/mised" / f"{split}.jsonl").read_text().splitlines():
            d = json.loads(line)
            if d["meeting"]["meetingId"] in MEETINGS:
                misd.setdefault(d["meeting"]["meetingId"], []).append((split, d))
    for m in MEETINGS:
        st = stats["meetings"][m] = {}
        # ---- QMSum
        qpath = next((RAW / "qmsum/repo/data/ALL").glob(f"*/{m}.json"))
        q = json.loads(qpath.read_text())
        segs = [{"speaker": t["speaker"], "text": t["content"]} for t in q["meeting_transcripts"]]
        al = align_segments(m, segs)
        tok_all = sum(len(tokens(s["text"])) for s in segs)
        tok_ok = sum(len(tokens(s["text"])) for s, a in zip(segs, al) if a)
        st["qmsum_segments"] = len(segs)
        st["qmsum_segments_aligned"] = sum(1 for a in al if a)
        st["qmsum_token_share_aligned"] = round(tok_ok / tok_all, 3)
        n = 0
        for qi, item in enumerate(q["specific_query_list"]):
            ranges = [(int(a), int(b)) for a, b in item["relevant_text_span"]]
            ivs, share = span_times(ranges, al, segs)
            ok = share >= 0.5 and bool(ivs)
            rows.append({
                "id": f"qmsum-{m}-{qi:02d}", "source": "qmsum", "split": qpath.parent.name,
                "meetings": [m], "question": item["query"], "answerable": True,
                "answer": item["answer"], "gold": {m: ivs} if ok else {},
                "gold_total_s": round(sum(e - s for s, e in ivs), 1), "span_token_share_aligned": round(share, 3),
                "aligned": ok, "query_type": "specific",
            })
            n += 1
        st["qmsum_questions"] = n
        # ---- MISeD
        n = nal = nun = nctx = 0
        for split, d in misd.get(m, []):
            segs2 = [{"speaker": s["speakerName"], "text": s["text"]} for s in d["meeting"]["transcriptSegments"]]
            al2 = align_segments(m, segs2)
            t_all = sum(len(tokens(s["text"])) for s in segs2)
            t_ok = sum(len(tokens(s["text"])) for s, a in zip(segs2, al2) if a)
            st.setdefault("misd_dialogs", []).append(
                {"dialog": d["dialogId"], "split": split, "segments": len(segs2),
                 "segments_aligned": sum(1 for a in al2 if a), "token_share_aligned": round(t_ok / t_all, 3)})
            for ti, turn in enumerate(d["dialog"]["dialogTurns"] if "dialogTurns" in d["dialog"] else d["dialog"][0]["dialogTurns"]):
                meta = turn.get("queryMetadata", {})
                if meta.get("isContextDependent"):
                    nctx += 1
                    continue
                unans = bool(meta.get("isUnanswerable"))
                row = {
                    "id": f"misd-{m}-{d['dialogId'][:6]}-{ti:02d}", "source": "misd", "split": split,
                    "meetings": [m], "question": turn["query"], "answerable": not unans,
                    "answer": turn.get("response"), "query_type": meta.get("queryType", "").replace("QUERY_TYPE_", "").lower(),
                }
                if unans:
                    row.update(gold={}, gold_total_s=0.0, aligned=True, span_token_share_aligned=None)
                    nun += 1
                else:
                    ranges = [(r.get("startIndex", 0), r.get("endIndex", 0)) for r in turn.get("responseAttribution", {}).get("indexRanges", [])]
                    ivs, share = span_times(ranges, al2, segs2)
                    ok = bool(ranges) and share >= 0.5 and bool(ivs)
                    row.update(gold={m: ivs} if ok else {}, gold_total_s=round(sum(e - s for s, e in ivs), 1),
                               span_token_share_aligned=round(share, 3), aligned=ok)
                    nal += int(ok)
                rows.append(row)
                n += 1
        st.update(misd_questions=n, misd_answerable_aligned=nal, misd_unanswerable=nun, misd_skipped_context_dependent=nctx)
    stats["total_questions"] = len(rows)
    ans = [r for r in rows if r["answerable"]]
    stats["answerable_questions"] = len(ans)
    stats["answerable_aligned"] = sum(1 for r in ans if r["aligned"])
    stats["share_answerable_aligned"] = round(stats["answerable_aligned"] / len(ans), 3)
    for src in ("qmsum", "misd"):
        a = [r for r in ans if r["source"] == src]
        stats[f"{src}_answerable"] = len(a)
        stats[f"{src}_aligned"] = sum(1 for r in a if r["aligned"])
    return rows, stats


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    rows, stats = build()
    (OUT / "public_questions.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (OUT / "public_alignment.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats, indent=1))
