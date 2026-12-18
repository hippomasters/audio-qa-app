"""Reviewer 1 (Codex gpt-6.3-astra), BATCHED: few large calls, each meeting transcript once per call.
Usage: python3 eval/audit_batch_reviewer.py <out.jsonl> <max_chars_per_call> <hermes chat model args...>
Skips ids already parsed in out. One call at a time. On a 429 / usage-limit message: stop (no retry).
Only items whose JSON did not parse get ONE more call. Call log: eval/questions/audit/gpt_batch_calls.jsonl."""
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import audit_questions as aq  # noqa: E402

out, maxc, *margs = sys.argv[1:]
out, maxc = Path(out), int(maxc)
LOG = aq.AUD / "gpt_batch_calls.jsonl"
done = set()
if out.exists():
    for l in out.read_text().splitlines():
        r = json.loads(l)
        if r.get("parsed"):
            done.add(r["id"])
refs = aq.load_refs()
bm = aq.Bm25(refs)
items = [it for it in aq.own_items() if it["id"] not in done]
print("todo", len(items))

FORMAT = """
You are given SEVERAL items below, and the full transcripts of the meetings they use (each transcript once, in the TRANSCRIPTS section). Audit every item.
Answer with ONE JSON ARRAY and nothing else: one object per item, keyed by "id", each in the format above:
{"id": "<item id>", "verdicts": {"a": {...}, "b": {...}, "c": {...}, "d": {...}, "e": {...}, "f": {...}}, "overall": "accept|fixable|reject", "fix": null or {...}, "summary": "<one sentence>"}
"""


def item_block(it):
    unans = not it["answerable"]
    p = ["\n===== ITEM " + it["id"] + " (type: " + it["type"] + "; meetings: " + (", ".join(it["meetings"]) or "none (cross-recording)") + ") =====\nQuestion: " + it["question"] + "\n"]
    if unans:
        p.append("Gold: UNANSWERABLE (the drafter says the recordings do not answer it).\n")
        p.append("Drafter note: " + str(it.get("note")) + "\nTerms checked as absent from all 60 transcripts by script: " + str(it.get("absent_terms_checked")) + "\n")
    else:
        p.append("Gold answer: " + it["answer"] + "\nRoles named in the answer (drafter): " + str(it.get("roles_in_answer")) + "\nEvidence places (drafter; quotes found by script in one segment each):\n")
        for pl in it["places"]:
            p.append("- place '" + pl["label"] + "' in " + pl["meeting"] + ", span " + str(pl["span"][0]) + "-" + str(pl["span"][1]) + " s\n")
            for q in pl["quotes"]:
                p.append("    segment " + q["segment_id"] + " speaker " + str(q["speaker"]) + "(" + str(q["role"] or "-") + ") " + str(q["start"]) + "-" + str(q["end"]) + ' s, quoted words: "' + q["text"] + '"\n')
    if unans or it["cross"]:
        qt = it["question"] + (" " + it["answer"] if it.get("answer") else "")
        wins = bm.top(qt, 12 if it["meetings"] else 24, set(it["meetings"]))
        p.append("EXTRA LIBRARY PASSAGES for this item (BM25 over all 60 transcripts, NOT full meetings; use for items e/f):\n")
        for mid, lo, hi in wins:
            p.append("[" + mid + ", segments " + str(lo) + "-" + str(hi - 1) + "; speakers: " + aq.speakers_line(refs[mid]) + "]\n" + aq.render(mid, refs[mid], lo, hi) + "\n")
    return "".join(p)


def tr_block(mid):
    r = refs[mid]
    return "\n----- FULL TRANSCRIPT " + mid + " (speaker letters: " + aq.speakers_line(r) + "). Line: [segment-number time speaker(role)] text. Segment id = " + mid + "-<number>. -----\n" + aq.render(mid, r) + "\n"


def make_batches(its):
    its = sorted(its, key=lambda i: (i["meetings"][0] if i["meetings"] else "~", i["id"]))
    batches, cur, mset, size = [], [], set(), 0
    for it in its:
        blk = len(item_block(it))
        new = [m for m in it["meetings"] if m not in mset]
        add = blk + sum(len(tr_block(m)) for m in new)
        if cur and size + add > maxc:
            batches.append(cur)
            cur, mset, size = [], set(), 0
            new = list(it["meetings"])
            add = blk + sum(len(tr_block(m)) for m in new)
        cur.append(it)
        mset.update(it["meetings"])
        size += add
    if cur:
        batches.append(cur)
    return batches


def parse_arr(txt):
    a, b = txt.find("["), txt.rfind("]")
    if a < 0 or b < 0:
        return None
    try:
        j = json.loads(txt[a:b + 1])
    except Exception:
        return None
    return {x["id"]: x for x in j if isinstance(x, dict) and "verdicts" in x and "overall" in x and "id" in x}


def call(batch, tag):
    ms = []
    for it in batch:
        for m in it["meetings"]:
            if m not in ms:
                ms.append(m)
    prompt = aq.INSTR + FORMAT + "\n##### TRANSCRIPTS #####\n" + "".join(tr_block(m) for m in ms) + "\n##### ITEMS #####\n" + "".join(item_block(it) for it in batch) + "\nNow audit all items. Output the JSON array only.\n"
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False, dir="/tmp") as f:
        f.write(prompt)
    t = time.time()
    p = subprocess.run(["hermes", "chat", "--query-file", f.name, "-Q", "--safe-mode", "--ignore-rules", "--max-turns", "1", *margs], capture_output=True, text=True, timeout=3000, cwd="/tmp")
    Path(f.name).unlink(missing_ok=True)
    raw = p.stdout + p.stderr[-500:]
    got = parse_arr(p.stdout) or {}
    with LOG.open("a") as f:
        f.write(json.dumps({"tag": tag, "items": len(batch), "meetings": len(ms), "prompt_chars": len(prompt), "approx_tokens": len(prompt) // 3, "secs": round(time.time() - t), "parsed": len(got), "rc": p.returncode}) + "\n")
    low = raw.lower()
    limited = ("429" in raw or "usage limit" in low or "rate-limited" in low) and not got
    return raw, got, limited


def save(batch, got):
    with out.open("a") as fo:
        for it in batch:
            if it["id"] in got:
                fo.write(json.dumps({"id": it["id"], "reviewer": "gpt-6.3-astra", "model_args": margs, "parsed": got[it["id"]], "batched": True}) + "\n")


if __name__ == "__main__":
    for bi, batch in enumerate(make_batches(items)):
        raw, got, limited = call(batch, "b" + str(bi))
        if limited:
            print("USAGE LIMIT, stopping (no retry). Message:", raw[-400:])
            sys.exit(2)
        save(batch, got)
        miss = [it for it in batch if it["id"] not in got]
        if miss:
            raw, got2, limited = call(miss, "b" + str(bi) + "-retry")
            if limited:
                print("USAGE LIMIT on retry, stopping.", raw[-300:])
                sys.exit(2)
            save(miss, got2)
        print("batch", bi, "items", len(batch), "parsed", len(got), flush=True)
    print("finished")
