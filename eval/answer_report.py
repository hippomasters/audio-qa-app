"""Print the tables of ANSWER.md (markdown) from eval/results/answer/scores.json, retrieval.json and judge/out.jsonl."""
from __future__ import annotations

import json
from pathlib import Path

import os

OUT = Path(__file__).resolve().parents[1] / "eval" / "results" / ("final" if os.environ.get("AQA_STAGE") == "final" else "answer")
if os.environ.get("AQA_STAGE") == "final" and os.environ.get("AQA_SUB"):
    OUT = OUT / os.environ["AQA_SUB"]
s = json.loads((OUT / "scores.json").read_text())["configs"]
ret = json.loads((OUT / "retrieval.json").read_text())


def f(x, d=3):
    return "n/a" if x is None else (f"{x:.{d}f}" if isinstance(x, float) else str(x))


def row(c):
    j = c["judge_flag_all"]
    r = c["refusal_flag_all"]
    return (f"| {c['model']} | {c['k']} | {f(j['correct_mean_0to2'])} | {f(j['correct_full_share'])} | {f(j['faithful_share'])} | "
            f"{f(c['cite_prec'])} | {f(c['cite_rec'])} | {f(r['refusal_precision'])} | {f(r['refusal_recall'])} | {f(c['valid_json_share'])} |")


H = "| Model | k | Correct (0-1) | Fully correct | Faithful | Cite prec. | Cite recall | Refusal prec. | Refusal recall | Valid JSON |\n|---|---|---|---|---|---|---|---|---|---|"
print("### Quality\n" + H)
for key in s:
    print(row(s[key]))
print("\n### Latency (seconds, one question at a time) and memory")
print("| Model | k | Prompt tok. p50 | TTFT p50 | TTFT p95 | Generate p50 | Generate p95 | To first token p50 | Total p50 | Total p95 | Peak VRAM MiB |\n|---|---|---|---|---|---|---|---|---|---|---|")
for key, c in s.items():
    L = c["lat"]
    print(f"| {c['model']} | {c['k']} | {f(c['prompt_tokens_p50'], 0)} | {f(L['ttft']['p50'])} | {f(L['ttft']['p95'])} | {f(L['gen_s']['p50'])} | {f(L['gen_s']['p95'])} | "
          f"{f(L['to_first_token_s']['p50'])} | {f(L['total_s']['p50'])} | {f(L['total_s']['p95'])} | {c['meta'].get('vram_peak_mib')} |")
rows = ret["rows"]
import numpy as np
for st in ("embed_s", "search_s", "rerank_s"):
    v = [r[st] for r in rows.values()]
    print(f"\n{st}: p50 {np.percentile(v, 50):.3f}  p95 {np.percentile(v, 95):.3f}")
print("reranker load s", ret["reranker_load_s"], "peak MiB", ret["vram_peak_mib"])
print("\n### Judge by question type (correct 0-1, flag-only)")
types = sorted({t for c in s.values() for t in c["judge_flag_by_type"]})
print("| Model | k | " + " | ".join(types) + " |\n|---|---|" + "---|" * len(types))
for key, c in s.items():
    print(f"| {c['model']} | {c['k']} | " + " | ".join(f(c["judge_flag_by_type"].get(t)) for t in types) + " |")
print("\n### Refusal rule: flag only vs flag + floor (half B; floor chosen on half A)")
print("| Model | k | Floor | Rule | Refusal prec. | Refusal recall | Wrong refusals (B) | Decision acc. (B) | Correct 0-1 (B) |\n|---|---|---|---|---|---|---|---|---|")
for key, c in s.items():
    for rule, rs, js in (("flag", c["refusal_flag_B"], c["judge_flag_B"]), ("flag+floor", c["refusal_floor_B"], c["judge_floor_B"])):
        print(f"| {c['model']} | {c['k']} | {f(c['floor'], 2) if rule != 'flag' else '-'} | {rule} | {f(rs['refusal_precision'])} | {f(rs['refusal_recall'])} | "
              f"{rs['wrong_refusals_of_answerable']} | {f(rs['decision_acc'])} | {f(js['correct_mean_0to2'])} |")
c = s.get("qwen3.5_9b|k5")
if c:
    print("\n### Fixed floor sweep, qwen3.5:9b k=5, all 147 questions; AUROC of top-1 reranker score:", c["top1_rerank_auroc"])
    print("| Floor | Refusal prec. | Refusal recall | Wrong refusals | Decision acc. | Correct 0-1 |\n|---|---|---|---|---|---|")
    r = c["refusal_flag_all"]
    print(f"| none (flag only) | {f(r['refusal_precision'])} | {f(r['refusal_recall'])} | {r['wrong_refusals_of_answerable']} | {f(r['decision_acc'])} | {f(c['judge_flag_all']['correct_mean_0to2'])} |")
    for fl, v in c["floor_sweep"].items():
        r = v["all"]
        print(f"| {fl} | {f(r['refusal_precision'])} | {f(r['refusal_recall'])} | {r['wrong_refusals_of_answerable']} | {f(r['decision_acc'])} | {f(v['judge_all']['correct_mean_0to2'])} |")
jo = OUT / "judge" / "out.jsonl"
if jo.exists():
    ok = [json.loads(l) for l in jo.read_text().splitlines()]
    ok = [r for r in ok if r.get("ok")]
    print("\njudge calls (ok):", len(ok), "approx input tokens", sum(r["approx_in_tokens"] for r in ok), "approx output tokens", sum(r["approx_out_tokens"] for r in ok))