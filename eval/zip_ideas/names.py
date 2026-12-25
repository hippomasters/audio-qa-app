"""Idea 3: search by the name of a speaker, on development questions over the 60 meetings (CPU, saved vectors, no model).

python eval/zip_ideas/names.py <checkout with speakers.py> <app checkout with the data> <folder with levers/data/lever_manifest.json>
"""
import importlib.util
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from search import Vectors, ask, fuse, group, lines, old, paired, share  # noqa: E402

from library_retrieval import covers, required_places  # noqa: E402

ROLES = {"PM": "Project Manager", "UI": "User Interface Designer", "ME": "Marketing Expert", "ID": "Industrial Designer"}
WORDING = [(r"\bmarketing(?: person| expert)?\b", "Marketing Expert"), (r"\buser interface(?: designer)?\b", "User Interface Designer")]
TOP, CHOICES = 5, 20


def package_speakers(checkout):
    """speakers.py of the package on the current store module, so that only this idea changes."""
    spec = importlib.util.spec_from_file_location("audioqa.retrieval.speakers_package", checkout / "audioqa/retrieval/speakers.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def role_names(app, m):
    """Label -> name of the role whose reference speech overlaps most (rule of paired_dev.role_names)."""
    segments = json.loads((app / f"eval/results/transcripts_library/{m}.json").read_text())["segments"]
    ref = [r for r in json.loads((app / f"eval/data/{m}/reference.json").read_text())["segments"] if r.get("role") in ROLES]
    time = {}
    for s in segments:
        for r in ref:
            both = min(s["end"], r["end"]) - max(s["start"], r["start"])
            if both > 0:
                by = time.setdefault(s["speaker"], Counter())
                by[r["role"]] += both
    return {speaker: ROLES[by.most_common(1)[0][0]] for speaker, by in time.items()}


def known(case, names, q, total):
    right = {m: names[m] for m in q["gold"] if names.get(m)}
    if case == "role in each meeting":
        return [names]
    if case == "only the right meetings":
        return [right]
    if case == "person":
        teams = {m[:6] for m in right}
        return [{m: v for m, v in names.items() if m[:6] in teams}]
    others = [m for m in sorted(names) if m not in right and names[m]]
    size = min(len(others), total // 2 - len(right))
    return [{**right, **{m: names[m] for m in random.Random(seed).sample(others, size)}} for seed in range(CHOICES)]


def main():
    sp = package_speakers(Path(sys.argv[1]))
    app, levers = Path(sys.argv[2]), Path(sys.argv[3])
    dev = json.loads((levers / "levers/data/lever_manifest.json").read_text())["ids"]
    Q = {q["id"]: q for q in lines(app / "eval/questions/test_v3.jsonl")}
    V = Vectors(app)
    meetings = sorted(set(V.rec))
    names = {m: role_names(app, m) for m in meetings}
    asked = {}
    for i in dev:
        q = Q[i]
        if q["answerable"] and q.get("aligned", True) and any(required_places(q)):
            text = q["question"]
            for pattern, name in WORDING:
                text = re.sub(pattern, name, text, flags=re.IGNORECASE)
            if sp.named_speakers(text, {m: names.get(m, {}) for m in q["gold"]})[0]:
                asked[i] = text
    normal = {i: [V.hit[r] for r in fuse(V.dense(i, 50, None), [h.chunk_rowid for h in ask(V.st, old.fts_query(Q[i]["question"]), 50, None)])] for i in asked}
    print(f"meetings with roles {sum(bool(v) for v in names.values())} of {len(meetings)}; questions {len(asked)}", dict(Counter(Q[i]["source"] for i in asked)),
          f"several places {sum(len(required_places(Q[i])) > 1 for i in asked)}")
    old_eval = json.loads((app / "eval/results/library/eval_results.json").read_text())["configs"]
    reranked = {r["id"]: r for r in next(c for c in old_eval if (c["key"], c["mode"], c["method"]) == ("H_t500h", "unscoped", "hybrid_rerank"))["rows"]}
    v1 = {q["id"]: q for q in lines(app / "eval/questions/test_v1.jsonl")}
    chars_per_token = 3.6
    base_chars = np.array([sum(len(h.text) for h in normal[i][:TOP]) for i in asked])
    for case in ("person", "role in each meeting", "name in half of the meetings", "only the right meetings"):
        five, added, seven, ids, stats, extra, longest, bounds = [], [], [], [], Counter(), [], 0, []
        for i, text in asked.items():
            q, vals = Q[i], []
            for given in known(case, names, q, len(meetings)):
                said = sp.speaker_search(V.st, text, given, meetings, 50)
                out = sp.top_with_speaker(sp.join_speaker(normal[i], said), TOP)
                new = out[TOP:]
                vals.append((share(normal[i][:TOP], q), share(out, q), share(normal[i][:TOP + len(new)], q)))
                extra.append(sum(len(h.text) for h in new) / chars_per_token)
                longest = max(longest, sum(len(h.text) for h in out) / chars_per_token)
                labels = sp.named_speakers(text, given)[0]
                stats["cases"] += 1
                stats["cases with added passages"] += bool(new)
                for h in new:
                    stats["added"] += 1
                    stats["right recording"] += h.recording_id in q["gold"]
                    stats["same team, other recording"] += h.recording_id not in q["gold"] and h.recording_id[:6] in {m[:6] for m in q["gold"]}
                    stats["right place"] += any(covers(h, iv) for place in required_places(q) for iv in place)
                    stats["person says under 10 words"] += sum(len(t["text"].split()) for t in h.turns if t["speaker"] in labels.get(h.recording_id, ())) < 10
                if len(required_places(q)) == 1 and i in reranked and i in v1 and v1[i]["question"] == q["question"] and v1[i]["gold"] == q["gold"]:
                    r = reranked[i]
                    good = [any(covers(h, iv) for iv in required_places(q)[0]) for h in said]
                    low, high = (1, 1) if r["r5"] else (int(any(good[:2])), int(any(good[:2 + TOP])))
                    bounds.append((i, r["r5"], low, high, r["r10"]))
            five.append(np.mean([v[0] for v in vals]))
            added.append(np.mean([v[1] for v in vals]))
            seven.append(np.mean([v[2] for v in vals]))
            ids.append(i)
        groups = [group(Q[i]) for i in ids]
        print(f"\n{case}")
        print("  5 passages -> with added        " + paired(five, added, groups))
        print("  same number, normal -> added    " + paired(seven, added, groups))
        for source in ("own", "misd", "qmsum"):
            k = [n for n, i in enumerate(ids) if Q[i]["source"] == source]
            if k:
                print(f"    {source:5s} n={len(k)}{' (n < 30)' if len(k) < 30 else ''}: 5 passages {100 * np.mean([five[n] for n in k]):.1f}, same number {100 * np.mean([seven[n] for n in k]):.1f}, with added {100 * np.mean([added[n] for n in k]):.1f}")
        n = stats["added"]
        print(f"  added passages {n} in {stats['cases with added passages']} of {stats['cases']} cases; " + ", ".join(f"{k} {100 * stats[k] / max(1, n):.1f} %" for k in ("right recording", "same team, other recording", "right place", "person says under 10 words")))
        print(f"  extra tokens: median {np.median(extra):.0f}, largest {max(extra):.0f}; passages now median {np.median(base_chars) / chars_per_token:.0f}, longest with added {longest:.0f}")
        if bounds:
            b = np.array([x[1:] for x in bounds], float)
            g = [group(Q[x[0]]) for x in bounds]
            print(f"  with the reranker, one place, {len({x[0] for x in bounds})} questions: top 5 {100 * b[:, 0].mean():.1f}, with added between {100 * b[:, 1].mean():.1f} and {100 * b[:, 2].mean():.1f}, 7 normal passages at most {100 * b[:, 3].mean():.1f}")
            print("    worst case, 10 normal -> added " + paired(b[:, 3], b[:, 1], g))


if __name__ == "__main__":
    main()
