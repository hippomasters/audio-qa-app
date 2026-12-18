"""Stage 4 scoring: non-LLM metrics + judge scores -> eval/results/answer/scores.json (all numbers of ANSWER.md).

Refusal rules: "flag" = refuse when the model flag says answerable=false, or no valid citation, or invalid output.
               "floor" = flag rule + refuse when the top reranker score < floor. Floor is chosen on half A, reported on half B.
Positive class for refusal precision/recall = "system refuses".
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))
from answer_eval import OUT  # noqa: E402  (results/final when AQA_STAGE=final)

from answer_eval import Hit, subset_questions  # noqa: E402
from answer_judge import configs  # noqa: E402
from audioqa.verify import verify  # noqa: E402
from library_retrieval import covers, required_places  # noqa: E402


def pct(xs, p):
    xs = [x for x in xs if x is not None]
    return round(float(np.percentile(xs, p)), 3) if xs else None


def mean(xs):
    xs = [x for x in xs if x is not None]
    return round(float(np.mean(xs)), 4) if xs else None


def load_judge() -> dict:
    j = {}
    p = OUT / "judge" / "out.jsonl"
    if p.exists():
        for l in p.read_text().splitlines():
            r = json.loads(l)
            if r.get("ok"):
                for x in r["results"]:
                    j[x["key"]] = x
    return j


def per_question(model, k, path, ret, qd, floor=None) -> dict:
    rows = {}
    for l in path.read_text().splitlines():
        r = json.loads(l)
        if r["id"] not in qd:  # not in the audited set
            continue
        q = qd[r["id"]]
        rr = ret[r["id"]]
        hits = [Hit(h) for h in rr["hits"][:k]]
        top = rr["hits"][0]["score"] if rr["hits"] else None
        v = verify(r["raw"], hits, floor, top)
        places = required_places(q) if q["answerable"] else []
        cp = cr = None
        if v.answerable and q["answerable"] and v.citations:
            allp = [iv for pl in places for iv in pl]
            cp = mean([int(any(covers(c, iv) for iv in allp)) for c in v.citations])
            cr = mean([int(any(covers(c, iv) for c in v.citations for iv in pl)) for pl in places])
        rows[r["id"]] = {"answered": v.answerable, "reason": v.refusal_reason, "n_cites": len(v.citations), "dropped": len(v.dropped),
                         "cite_prec": cp, "cite_rec": cr, "top": top, "half": q["half"], "answerable": q["answerable"], "type": q["type"],
                         "ttft": r["ttft_s"], "gen_s": r["gen_s"], "ptok": r["prompt_tokens"], "otok": r["output_tokens"],
                         "valid_json": isinstance(r["raw"], dict), "embed_s": rr["embed_s"], "search_s": rr["search_s"], "rerank_s": rr["rerank_s"],
                         "key": f"{model}|k{k}|{r['id']}"}
    return rows


def refusal_stats(rows) -> dict:
    un = [r for r in rows if not r["answerable"]]
    an = [r for r in rows if r["answerable"]]
    tp = sum(1 for r in un if not r["answered"])
    fp = sum(1 for r in an if not r["answered"])
    ref = tp + fp
    return {"n": len(rows), "n_unans": len(un), "refusal_precision": round(tp / ref, 3) if ref else None,
            "refusal_recall": round(tp / len(un), 3) if un else None, "wrong_refusals_of_answerable": fp,
            "answerable_answered": len(an) - fp, "decision_acc": round((tp + len(an) - fp) / len(rows), 3)}


def choose_floor(rows_flag) -> tuple[float, dict]:
    """Choose the floor on half A: maximise refusal decision accuracy (ties: the lowest floor)."""
    a = [r for r in rows_flag if r["half"] == "A" and r["top"] is not None]
    cands = sorted({0.0} | {r["top"] for r in a})
    best = None
    for f in cands:
        ok = 0
        for r in a:
            ans = r["answered"] and r["top"] >= f
            ok += (ans == r["answerable"])
        if best is None or ok > best[0]:
            best = (ok, f)
    f = best[1]
    return f, {"half_A_acc": round(best[0] / len(a), 3), "n_A": len(a)}


def judge_stats(rows, j, rule_rows=None) -> dict:
    """Judge means over all answerable questions (refused = 0 for correctness) and over answered ones."""
    an = [r for r in rows if r["answerable"]]
    corr, faith, corr_ans, ok2 = [], [], [], 0
    ref_ok = []
    n_missing = 0
    for r in rows:
        x = j.get(r["key"])
        if r["answerable"]:
            if not r["answered"]:
                corr.append(0)
                continue
            if x is None or x.get("correctness") is None:
                n_missing += 1
                continue
            corr.append(x["correctness"])
            corr_ans.append(x["correctness"])
            faith.append(x["faithfulness"])
        else:
            if r["answered"]:
                ref_ok.append(0 if (x is None or not x.get("refusal_ok")) else 1)
            else:
                ref_ok.append(1)
    return {"correct_mean_0to2": round(float(np.mean(corr)) / 2, 3) if corr else None,
            "correct_full_share": round(sum(1 for c in corr if c == 2) / len(corr), 3) if corr else None,
            "correct_2or1_share": round(sum(1 for c in corr if c >= 1) / len(corr), 3) if corr else None,
            "correct_given_answered": round(float(np.mean(corr_ans)) / 2, 3) if corr_ans else None,
            "faithful_share": mean(faith), "unans_refusal_ok": mean(ref_ok), "judge_missing": n_missing, "n_answerable": len(an)}


def main() -> None:
    ret = json.loads((OUT / "retrieval.json").read_text())["rows"]
    qd = {q["id"]: q for q in subset_questions()}
    j = load_judge()
    res = {"configs": {}}
    for model, k, path in configs():
        meta = {}
        mp = OUT / f"meta_{model}_k{k}.json"
        if mp.exists():
            meta = json.loads(mp.read_text())
        rows = list(per_question(model, k, path, ret, qd).values())
        floor, fl = choose_floor(rows)
        rows_f = list(per_question(model, k, path, ret, qd, floor).values())
        B = lambda rs: [r for r in rs if r["half"] == "B"]  # noqa: E731
        cfg = {
            "model": model, "k": k, "n": len(rows), "meta": meta, "floor": floor, **fl,
            "valid_json_share": mean([int(r["valid_json"]) for r in rows]),
            "dropped_citation_share": round(sum(1 for r in rows if r["dropped"]) / len(rows), 3),
            "cite_prec": mean([r["cite_prec"] for r in rows]), "cite_rec": mean([r["cite_rec"] for r in rows]),
            "refusal_flag_all": refusal_stats(rows), "refusal_flag_B": refusal_stats(B(rows)),
            "refusal_floor_all": refusal_stats(rows_f), "refusal_floor_B": refusal_stats(B(rows_f)),
            "judge_flag_all": judge_stats(rows, j), "judge_floor_all": judge_stats(rows_f, j),
            "judge_flag_B": judge_stats(B(rows), j), "judge_floor_B": judge_stats(B(rows_f), j),
            "judge_flag_by_type": {t: judge_stats([r for r in rows if r["type"] == t and r["answerable"]], j)["correct_mean_0to2"]
                                   for t in sorted({r["type"] for r in rows if r["answerable"]})},
            "lat": {s: {"p50": pct([r[s] for r in rows], 50), "p95": pct([r[s] for r in rows], 95)}
                    for s in ("embed_s", "search_s", "rerank_s", "ttft", "gen_s")},
            "prompt_tokens_p50": pct([r["ptok"] for r in rows], 50), "output_tokens_p50": pct([r["otok"] for r in rows], 50),
        }
        sweep = {}
        for f in (0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7):
            rf = list(per_question(model, k, path, ret, qd, f).values())
            sweep[str(f)] = {"all": refusal_stats(rf), "judge_all": judge_stats(rf, j)}
        cfg["floor_sweep"] = sweep
        pos = [r["top"] for r in rows if r["answerable"] and r["top"] is not None]
        neg = [r["top"] for r in rows if not r["answerable"] and r["top"] is not None]
        wins = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
        cfg["top1_rerank_auroc"] = round(wins / (len(pos) * len(neg)), 3) if pos and neg else None
        tot = [(r["embed_s"] or 0) + (r["search_s"] or 0) + (r["rerank_s"] or 0) + (r["gen_s"] or 0) for r in rows]
        cfg["lat"]["total_s"] = {"p50": pct(tot, 50), "p95": pct(tot, 95)}
        ttf = [(r["embed_s"] or 0) + (r["search_s"] or 0) + (r["rerank_s"] or 0) + (r["ttft"] or 0) for r in rows if r["ttft"] is not None]
        cfg["lat"]["to_first_token_s"] = {"p50": pct(ttf, 50), "p95": pct(ttf, 95)}
        res["configs"][f"{model}|k{k}"] = cfg
    (OUT / "scores.json").write_text(json.dumps(res, indent=1))
    for key, c in res["configs"].items():
        print(key, "valid", c["valid_json_share"], "cite P/R", c["cite_prec"], c["cite_rec"], "floor", round(c["floor"], 3),
              "refusal flag", c["refusal_flag_all"]["refusal_precision"], c["refusal_flag_all"]["refusal_recall"],
              "gen p50", c["lat"]["gen_s"]["p50"], "ttft p50", c["lat"]["ttft"]["p50"], "judge", c["judge_flag_all"]["correct_mean_0to2"])


if __name__ == "__main__":
    main()
