"""Build compact map-reduce packets for reviewer 2 (Gemma 4 31B, 4-bit, T4 x2, ~5-6k token budget).

Why: full packets (median ~11k, max ~45k tokens) ran out of GPU memory on 2x T4. Here each item gets
  - a reduce prompt: rubric + item + transcript windows (+- WIN_S s) around the evidence places (answerable items);
  - map windows for unanswerable and cross items: passages that a first pass reads ("does this passage contain
    the answer? quote it"). The reduce step then reads the map findings instead of the transcripts.
Unanswerable items: map windows are the best BM25 passages of the named meeting(s) and of the library, NOT the whole
transcript. This is a limit versus reviewer 1 (full transcripts); AUDIT.md states it.
Usage (repo root): python3 eval/audit_gemma_packets.py  -> eval/questions/audit/work/packets_gemma.jsonl
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import audit_questions as aq  # noqa: E402

WORK = aq.WORK
WIN_S = 150.0
REDUCE_CHARS = 8500   # transcript text in the reduce prompt (rubric+item add ~7k chars; 1 token ~ 2.5-3 chars here)
MAP_CHARS = 9000
JSON_MAP = ('Answer with ONE JSON object only: {"contains": "yes|partial|no", "quotes": [{"segment_id": "<meeting>-<number>", '
            '"text": "<verbatim words, at most 25>"}], "note": "<under 20 words>"}\n')
MAP_Q = ("You read passages of AMI meeting transcripts. Line format: [segment-number time speaker(role)] text; "
         "segment id = <meeting>-<number>.\n")
REDUCE_NOTE = ("\nNOTE ON ITEMS e AND f: you do not have the full transcripts. A first-pass reader looked at passages chosen by "
               "keyword search (see PASSAGE FINDINGS) and quoted what it found. Judge e and f from these findings. "
               "If the findings show no relevant text, give \"pass\" for e/f. Keep each reason under 25 words. "
               "Output the JSON object only.\n")
PLAIN_NOTE = "\nKeep each reason under 25 words. Output the JSON object only.\n"


def windows_for(it, refs, win):
    out = []
    by_m = {}
    for pl in it.get("places") or []:
        by_m.setdefault(pl["meeting"], []).append((pl["span"][0] - win, pl["span"][1] + win))
    for mid, spans in by_m.items():
        r = refs[mid]
        idx = [i for i, s in enumerate(r["segments"]) if any(s["start"] <= hi and s.get("end", s["start"]) >= lo for lo, hi in spans)]
        if not idx:
            continue
        blocks, cur = [], [idx[0]]
        for i in idx[1:]:
            if i == cur[-1] + 1:
                cur.append(i)
            else:
                blocks.append(cur)
                cur = [i]
        blocks.append(cur)
        out.append(f"\n----- {mid} (speaker letters: {aq.speakers_line(r)}). Transcript text near the evidence places. -----\n")
        for b in blocks:
            out.append(aq.render(mid, r, b[0], b[-1] + 1) + "\n...\n")
    return "".join(out)


def reduce_head(it):
    unans = not it["answerable"]
    parts = [aq.INSTR, f"\n===== ITEM {it['id']} (type: {it['type']}) =====\nQuestion: {it['question']}\n"]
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
    return "".join(parts)


def chunk_passages(passages, limit):
    chunks, cur, n = [], [], 0
    for head, body in passages:
        t = f"\n[{head}]\n{body}\n"
        if len(t) > limit:
            t = t[:limit]
        if cur and n + len(t) > limit:
            chunks.append("".join(cur))
            cur, n = [], 0
        cur.append(t)
        n += len(t)
    if cur:
        chunks.append("".join(cur))
    return chunks


def build():
    refs = aq.load_refs()
    bm_lib = aq.Bm25(refs, win=14, stride=7)
    bm_big = aq.Bm25(refs, win=30, stride=15)
    out = []
    for it in aq.own_items():
        unans = not it["answerable"]
        meetings = list(it["meetings"])
        q_text = it["question"] + (" " + it["answer"] if it.get("answer") else "")
        passages = []
        task = ""
        if unans:
            others = set(refs) - set(meetings)
            if meetings:
                for mid, lo, hi in bm_big.top(q_text, 4, others):
                    passages.append((f"{mid}, segments {lo}-{hi - 1}", aq.render(mid, refs[mid], lo, hi)))
            for mid, lo, hi in bm_lib.top(q_text, 8 if meetings else 18, set(meetings)):
                passages.append((f"{mid}, segments {lo}-{hi - 1}", aq.render(mid, refs[mid], lo, hi)))
            task = f"Question: {it['question']}\nDo the passages above contain information that answers the question, fully or partly? " + JSON_MAP
        elif it["cross"]:
            used = {pl["meeting"] for pl in it["places"]}
            for mid, lo, hi in bm_lib.top(q_text, 8, used):
                passages.append((f"{mid}, segments {lo}-{hi - 1}", aq.render(mid, refs[mid], lo, hi)))
            task = (f"Question: {it['question']}\nGold answer: {it['answer']}\nDo the passages above (from other meetings) add, change or contradict part of this answer about the same topic? " + JSON_MAP)
        maps = [{"text": MAP_Q + c + "\n" + task} for c in chunk_passages(passages, MAP_CHARS)] if task else []
        win = WIN_S
        body = windows_for(it, refs, win) if it["answerable"] else ""
        while len(body) > REDUCE_CHARS and win > 15:
            win *= 0.7
            body = windows_for(it, refs, win)
        if len(body) > REDUCE_CHARS:
            body = body[:REDUCE_CHARS]
        out.append({"id": it["id"], "type": it["type"], "head": reduce_head(it), "body": body,
                    "note": REDUCE_NOTE if maps else PLAIN_NOTE, "maps": maps, "win_s": round(win, 1)})
    with (WORK / "packets_gemma.jsonl").open("w") as f:
        for r in out:
            f.write(json.dumps(r) + "\n")
    sizes = sorted(len(r["head"]) + len(r["body"]) + len(r["note"]) for r in out)
    mlen = sorted(len(m["text"]) for r in out for m in r["maps"])
    print(len(out), "items; reduce chars (before findings) median", sizes[len(sizes) // 2], "max", sizes[-1])
    print("map calls", len(mlen), "map chars median", mlen[len(mlen) // 2], "max", mlen[-1])
    print("items with shrunk window:", sum(1 for r in out if r["win_s"] < WIN_S))


if __name__ == "__main__":
    build()
