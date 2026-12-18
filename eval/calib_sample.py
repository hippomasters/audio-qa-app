"""Stage 5 calibration sample: 100 qwen3.5:9b k5 answers, stratified, for Aditya's hand labels.
Strata (fixed seed): answerable+answered 50, answerable+refused 15, unanswerable+answered 20, unanswerable+refused 15
(if a stratum is short, the rest is filled from answerable+answered).
Out: eval/results/final/calibration/sample.json (ids, strata), LABEL_SHEET.md (what to read), labels.csv (to fill in).
Run: AQA_STAGE=final python3 eval/calib_sample.py
"""
from __future__ import annotations

import csv
import json
import os
import random
import sys
from collections import Counter
from pathlib import Path

os.environ["AQA_STAGE"] = "final"
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "eval")]
from answer_eval import OUT, Hit, subset_questions  # noqa: E402
from audioqa.answer import fmt_time  # noqa: E402
from audioqa.verify import verify  # noqa: E402

PLAN = {"ans_answered": 50, "ans_refused": 15, "unans_answered": 20, "unans_refused": 15}
CAL = OUT / "calibration"


def main() -> None:
    qs = {q["id"]: q for q in subset_questions()}
    ret = json.loads((OUT / "retrieval.json").read_text())["rows"]
    pool: dict[str, list] = {k: [] for k in PLAN}
    for line in (OUT / "gen_qwen3.5_9b_k5.jsonl").read_text().splitlines():
        r = json.loads(line)
        q = qs[r["id"]]
        v = verify(r["raw"], [Hit(h) for h in ret[r["id"]]["hits"][:5]])
        s = ("ans_" if q["answerable"] else "unans_") + ("answered" if v.answerable else "refused")
        pool[s].append((q, v))
    print("pool sizes", {k: len(v) for k, v in pool.items()})
    rng = random.Random(20261216)
    chosen = []
    short = 0
    for s, n in PLAN.items():
        rng.shuffle(pool[s])
        take = pool[s][:n]
        short += n - len(take)
        chosen += [(s, q, v) for q, v in take]
    if short:
        chosen += [("ans_answered", q, v) for q, v in pool["ans_answered"][PLAN["ans_answered"]:PLAN["ans_answered"] + short]]
    rng.shuffle(chosen)
    CAL.mkdir(parents=True, exist_ok=True)
    md = ["# Calibration labels (100 answers, qwen3.5:9b k5)\n",
          "Fill in `labels.csv`, one row per item. Use the rules below. Do not look at judge scores first.\n",
          "- correctness: 2 = same key facts as the gold; 1 = partly right (misses an important part or adds a wrong detail); 0 = wrong or does not answer. Leave empty when the gold is NO ANSWER. A refusal of an answerable question = 0.",
          "- faithfulness: 1 = every claim of the answer is in the cited passages; 0 = not. Leave empty for refusals.",
          "- refusal_ok: only when the gold is NO ANSWER: 1 = the system says the answer is not there; 0 = it gives an answer.\n"]
    sample = []
    for n, (s, q, v) in enumerate(chosen, 1):
        cid = f"c{n:03d}"
        sample.append({"cid": cid, "id": q["id"], "stratum": s})
        gold = q["answer"] if q["answerable"] else "NO ANSWER (the recording does not contain the answer)"
        md.append(f"\n## {cid}\n**Question:** {q['question']}\n\n**Gold:** {gold}\n\n**System answer:** {v.answer}\n")
        for c in v.citations:
            md.append(f"> [{c.n}] {c.recording_id} {fmt_time(c.start)}-{fmt_time(c.end)}: {' '.join(c.text.split())}\n")
        if not v.citations:
            md.append("_(no cited passages)_\n")
    with (CAL / "judge_items.jsonl").open("w") as f:  # input for the second judge (Gemma, Kaggle)
        for it, (s, q, v) in zip(sample, chosen):
            f.write(json.dumps({"cid": it["cid"], "id": q["id"], "question": q["question"],
                                "gold": q["answer"] if q["answerable"] else "NO ANSWER (the recording does not contain the answer)",
                                "answer": v.answer, "refused": not v.answerable,
                                "cited": [f"[{c.n}] ({c.recording_id} {fmt_time(c.start)}-{fmt_time(c.end)})\n{c.text}" for c in v.citations]}) + "\n")
    (CAL / "sample.json").write_text(json.dumps(sample, indent=1))
    (CAL / "LABEL_SHEET.md").write_text("\n".join(md))
    if (CAL / "labels.csv").exists():  # never overwrite Aditya's labels
        print("labels.csv exists: kept")
        return
    with (CAL / "labels.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["cid", "correctness", "faithfulness", "refusal_ok", "note"])
        for it in sample:
            w.writerow([it["cid"], "", "", "", ""])
    print("sample", Counter(x["stratum"] for x in sample), "->", CAL)


if __name__ == "__main__":
    main()
