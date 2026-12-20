"""Score the LangChain A/B runs against the rules in PLAN.md -> eval/langchain_ab/RESULTS.json (+ printed summary)."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
MAIN = Path.home() / "Documents/Hermes/audio-qa-app"
sys.path[:0] = [str(ROOT), str(ROOT / "eval")]

from audioqa.verify import verify  # noqa: E402
from library_retrieval import covers, required_places  # noqa: E402

RNG = np.random.default_rng(20261220)
B = 5000


def ci(values):
    a = np.asarray(values, dtype=float)
    idx = RNG.integers(0, len(a), (B, len(a)))
    return [float(x) for x in np.percentile(a[idx].mean(axis=1), [2.5, 97.5])]


def paired_quantile(x, y, q):
    x, y = np.asarray(x, float), np.asarray(y, float)
    idx = RNG.integers(0, len(x), (B, len(x)))
    d = np.quantile(y[idx], q, axis=1) - np.quantile(x[idx], q, axis=1)
    return {"current": float(np.quantile(x, q)), "langchain": float(np.quantile(y, q)), "diff": float(np.quantile(y, q) - np.quantile(x, q)),
            "diff_ci95": [float(v) for v in np.percentile(d, [2.5, 97.5])]}


def latency_equal(p):
    lo, hi = p["diff_ci95"]
    return bool(lo <= 0 <= hi or (abs(lo) <= 0.05 * p["current"] and abs(hi) <= 0.05 * p["current"]) or hi < 0)


def load_preds(folder):
    out = {}
    for f in sorted(folder.glob("predictions-*.jsonl")):
        for line in f.read_text().splitlines():
            r = json.loads(line)
            out[(r["id"], r["arm"])] = r
    return out


def main():
    inputs = {r["id"]: r for r in map(json.loads, (MAIN / "eval/evidence_pilot/cloud_data/dev_inputs.jsonl").read_text().splitlines())}
    qs = {r["id"]: r for r in map(json.loads, (ROOT / "eval/questions/test_v1.jsonl").read_text().splitlines()) if r["id"] in inputs}
    assert len(inputs) == len(qs) == 119
    res = {"R1_R2": json.loads((HERE / "out/offline.json").read_text())}

    # ---- G: generation equality on Kaggle (119)
    g = load_preds(HERE / "cloud")
    ids = sorted(inputs)
    hits = {i: [SimpleNamespace(**h) for h in inputs[i]["hits"]] for i in ids}
    v = {(i, a): verify(g[i, a]["raw"], hits[i]) for i in ids for a in ("a0", "a0r", "a1", "a2")}
    tup = {k: (x.answer, x.answerable, [c.chunk_id for c in x.citations]) for k, x in v.items()}
    gen = {}
    for a in ("a0", "a0r", "a1", "a2"):
        row = {"n": len(ids), "valid_json": sum(g[i, a]["raw"] is not None for i in ids),
               "valid_citation_when_answering": sum(v[i, a].refusal_reason not in ("invalid_output", "no_valid_citation") for i in ids)}
        for grp, want in (("answerable", True), ("unanswerable", False)):
            sel = [i for i in ids if qs[i]["answerable"] == want]
            ref = [int(not v[i, a].answerable) for i in sel]
            row[f"refused_{grp}"] = {"n": len(sel), "small_sample": len(sel) < 30, "refused": sum(ref)}
            if a != "a0":
                base = [int(not v[i, "a0"].answerable) for i in sel]
                row[f"refused_{grp}"]["diff_vs_a0_ci95"] = ci(np.array(ref) - np.array(base))
        if a != "a0":
            row["decision_agrees_with_a0"] = sum(v[i, a].answerable == v[i, "a0"].answerable for i in ids)
            row["visible_output_identical_to_a0"] = sum(tup[i, a] == tup[i, "a0"] for i in ids)
            row["raw_text_identical_to_a0"] = sum(g[i, a]["text"] == g[i, "a0"]["text"] for i in ids)
        gen[a] = row
    for a in ("a1", "a2"):
        r = gen[a]
        r["equal_by_rule_2_quality"] = bool(
            r["decision_agrees_with_a0"] >= gen["a0r"]["decision_agrees_with_a0"]
            and r["valid_json"] >= gen["a0"]["valid_json"]
            and r["valid_citation_when_answering"] >= gen["a0"]["valid_citation_when_answering"]
            and all(lo <= 0 <= hi for lo, hi in (r["refused_answerable"]["diff_vs_a0_ci95"], r["refused_unanswerable"]["diff_vs_a0_ci95"])))
        r["texts_within_noise_floor"] = r["visible_output_identical_to_a0"] >= gen["a0r"]["visible_output_identical_to_a0"]
    res["G"] = gen

    # ---- L: laptop latency (60, paired); only complete question sets are used
    lp = load_preds(HERE / "laptop/gen")
    done = {i for i, _ in lp if all((i, a) in lp for a in ("a0", "a1", "a2"))}
    lp = {k: x for k, x in lp.items() if k[0] in done}
    lids = sorted({i for i, _ in lp})
    lat = {}
    for a in ("a1", "a2"):
        lat[a] = {"n": len(lids)}
        for key in ("gen_s", "ttft_s"):
            x = [lp[i, "a0"][key] for i in lids]
            y = [lp[i, a][key] for i in lids]
            lat[a][key] = {"median": paired_quantile(x, y, 0.5), "p95": paired_quantile(x, y, 0.95)}
        lat[a]["equal_by_rule_1"] = all(latency_equal(lat[a][k][q]) for k in ("gen_s",) for q in ("median", "p95"))
        lat[a]["decision_agrees_with_a0"] = sum(verify(lp[i, a]["raw"], hits[i]).answerable == verify(lp[i, "a0"]["raw"], hits[i]).answerable
                                                for i in lids)
    res["L"] = lat

    # ---- S: retrieval (119; quality on answerable questions with gold places)
    if not (HERE / "laptop/search.json").exists():
        (HERE / "RESULTS.json").write_text(json.dumps(res, indent=1))
        print(json.dumps(res, indent=1)[:12000])
        return
    sj = json.loads((HERE / "laptop/search.json").read_text())
    R = sj["results"]
    gold_ids = [i for i in ids if qs[i]["answerable"] and qs[i].get("aligned", True) and any(required_places(qs[i]))]

    def metrics(arm, i):
        ranked = [SimpleNamespace(chunk_id=c, recording_id=m, start=s, end=e) for c, m, s, e in R[arm][i]["ranked"]]
        places = required_places(qs[i])
        allp = [iv for pl in places for iv in pl]
        rel = [any(covers(h, iv) for iv in allp) for h in ranked]
        first = next((k + 1 for k, x in enumerate(rel[:10]) if x), None)
        got5 = [any(covers(h, iv) for h in ranked[:5] for iv in pl) for pl in places]
        return {"r1": float(any(rel[:1])), "r5": float(any(rel[:5])), "mrr": 1.0 / first if first else 0.0,
                "all5": float(all(got5)), "multi": len(places) > 1}

    def total_time(arm, i):
        t = R[arm][i]["t"]
        return t["total"] if "total" in t else t.get("embed", 0) + t.get("search", 0) + t.get("rerank", 0)

    search = {"n_questions": len(ids), "n_quality": len(gold_ids), "info": sj["info"]}
    base_m = {i: metrics("cur", i) for i in gold_ids}
    for arm in ("cur", "lc", "ce", "hfe", "ens", "split"):
        m = {i: metrics(arm, i) for i in gold_ids}
        row = {k: float(np.mean([m[i][k] for i in gold_ids])) for k in ("r1", "r5", "mrr")}
        multi = [i for i in gold_ids if m[i]["multi"]]
        row["all5_multi"] = {"n": len(multi), "small_sample": len(multi) < 30, "value": float(np.mean([m[i]["all5"] for i in multi])) if multi else None}
        row["errors"] = sum("error" in R[arm][i]["t"] for i in ids)
        if arm != "cur":
            row["identical_ranking_to_cur"] = sum([x[0] for x in R[arm][i]["ranked"]] == [x[0] for x in R["cur"][i]["ranked"]] for i in ids)
            for k in ("r1", "r5", "mrr"):
                d = [m[i][k] - base_m[i][k] for i in gold_ids]
                row[f"{k}_diff"] = float(np.mean(d))
                row[f"{k}_diff_ci95"] = ci(d)
            x = [total_time("cur", i) for i in ids]
            y = [total_time(arm, i) for i in ids]
            row["latency_s"] = {"median": paired_quantile(x, y, 0.5), "p95": paired_quantile(x, y, 0.95)}
            row["latency_equal_or_better"] = all(latency_equal(row["latency_s"][q]) for q in ("median", "p95"))
            if arm == "lc":
                row["pass"] = row["identical_ranking_to_cur"] == len(ids) and row["latency_equal_or_better"]
            else:
                row["pass"] = bool(row["errors"] == 0 and row["r5_diff"] >= 0 and row["mrr_diff"] >= 0
                                   and row["r1_diff_ci95"][1] >= 0 and row["latency_equal_or_better"])
        search[arm] = row
    res["S"] = search
    (HERE / "RESULTS.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1)[:12000])


if __name__ == "__main__":
    main()
