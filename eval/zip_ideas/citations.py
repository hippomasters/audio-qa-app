"""Idea 4: citations added by support.missing_support on the stored answers of the current pipeline (CPU, no model).

python eval/zip_ideas/citations.py <checkout with support.py> <app checkout> <audio-qa-context/eval/results> <answer_v2 folder with the GPT marks>
"""
import hashlib
import importlib.util
import json
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from search import group, lines, paired, share  # noqa: E402

from library_retrieval import covers, required_places  # noqa: E402


def package_support(checkout):
    spec = importlib.util.spec_from_file_location("audioqa.support_package", checkout / "audioqa/support.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def right(h, q, strict=False):
    for place in required_places(q):
        for rec, s, e in place:
            both = min(h.end, e) - max(h.start, s)
            if h.recording_id == rec and (both >= min(10, .5 * (e - s)) and both > 0 if strict else covers(h, (rec, s, e))):
                return True
    return False


def ratio(num, den, groups, seed=115):
    names, ix = np.unique(groups, return_inverse=True)
    a, b = np.bincount(ix, weights=num), np.bincount(ix, weights=den)
    draws = np.random.default_rng(seed).integers(0, len(names), (4000, len(names)))
    lo, hi = np.nanquantile(a[draws].sum(1) / np.maximum(b[draws].sum(1), 1e-9), [.025, .975])
    return f"{100 * a.sum() / b.sum():.1f} % [{100 * lo:.1f}, {100 * hi:.1f}] of {b.sum():.0f}"


def main():
    sup = package_support(Path(sys.argv[1]))
    app, context, v2 = Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4])
    Q = {q["id"]: q for q in lines(app / "eval/questions/test_v3.jsonl")}
    saved = json.loads((app / "eval/results/final/retrieval.json").read_text())["rows"]
    rows = [r for n in (0, 1) for r in lines(context / f"refusal/cloud/settings-{n}.jsonl") if r["arm"] == "base"]
    marks = {(r["id"], r["sig"]): r["scores"] for r in lines(v2 / "runs/judge.jsonl")}
    key = json.loads((v2 / "runs/claims/key.json").read_text())
    sentence = {key[x["id"]]["id"]: x["c"] for x in lines(v2 / "runs/claims/scores.jsonl") if key[x["id"]]["arm"] == "base"}
    answered = [r for r in rows if r["answerable"]]
    counts, judged, per_sentence, use = Counter(), Counter(), Counter(), []
    for r in answered:
        q = Q[r["id"]]
        hits = [SimpleNamespace(**{k: h[k] for k in ("chunk_id", "recording_id", "start", "end", "text")}) for h in saved[r["id"]]["hits"][:5]]
        assert [h.chunk_id for h in hits] == r["prompt_chunks"]
        cited = {r["prompt_chunks"].index(c["chunk_id"]) for c in r["cited"]}
        extra = sup.missing_support(sup.without_labels(r["answer"], ()), [h.text for h in hits], cited)
        kind = "answerable" if q["answerable"] else "unanswerable"
        counts[kind] += 1
        counts[kind, "added"] += extra is not None
        sig = hashlib.sha256(json.dumps([r["answer"], [c["text"] for c in r["cited"]]]).encode()).hexdigest()
        if q["answerable"] and (m := marks.get((r["id"], sig))):
            judged[extra is not None, "n"] += 1
            judged[extra is not None, "supported"] += m[1]
            judged[extra is not None, "correct"] += m[0]
        if r["id"] in sentence:
            per_sentence[extra is not None, "n"] += 1
            per_sentence[extra is not None, "with a weak sentence"] += min(sentence[r["id"]]) < 1
        if q["answerable"] and q.get("aligned", True) and any(required_places(q)):
            use.append((q, hits, cited, extra))
    print("answers", {str(k): v for k, v in counts.items()})
    for name, c in (("first GPT mark", judged), ("GPT marks for each sentence", per_sentence)):
        for a in (True, False):
            if c[a, "n"]:
                print(f"  {name}, {'gets a citation' if a else 'no change'}: n={c[a, 'n']}{' (n < 30)' if c[a, 'n'] < 30 else ''}", {k[1]: v for k, v in c.items() if k[0] == a and k[1] != "n"})
    changed = [u for u in use if u[3] is not None]
    g = [group(u[0]) for u in changed]
    print(f"\nanswerable with places: {len(use)}, with another citation {len(changed)}, all 5 passages cited already {sum(len(u[2]) == len(u[1]) for u in use)}")
    for strict in (False, True):
        ok = [float(right(u[1][u[3]], u[0], strict)) for u in changed]
        rest = [np.mean([right(h, u[0], strict) for n, h in enumerate(u[1]) if n not in u[2]]) for u in changed]
        had = [np.mean([right(u[1][n], u[0], strict) for n in u[2]]) for u in changed]
        print(f"  {'strict' if strict else 'normal'} place: added passage right {sum(ok):.0f} of {len(ok)}, cited by the model {100 * np.mean(had):.1f} %")
        print("    uncited passages -> added passage  " + paired(rest, ok, g))
        a = np.array([[sum(right(u[1][n], u[0], strict) for n in u[2]), len(u[2]), u[3] is not None and right(u[1][u[3]], u[0], strict), u[3] is not None] for u in use], float)
        allg = [group(u[0]) for u in use]
        names, ix = np.unique(allg, return_inverse=True)
        s = np.stack([np.bincount(ix, weights=a[:, c]) for c in range(4)], 1)
        b = s[np.random.default_rng(115).integers(0, len(names), (4000, len(names)))].sum(1)
        t = a.sum(0)
        d = (b[:, 0] + b[:, 2]) / (b[:, 1] + b[:, 3]) - b[:, 0] / b[:, 1]
        lo, hi = np.quantile(d, [.025, .975])
        print(f"    citation precision {100 * t[0] / t[1]:.1f} -> {100 * (t[0] + t[2]) / (t[1] + t[3]):.1f} ({100 * ((t[0] + t[2]) / (t[1] + t[3]) - t[0] / t[1]):+.2f} [{100 * lo:+.2f}, {100 * hi:+.2f}])")
    before = [share([u[1][n] for n in u[2]], u[0]) for u in use]
    after = [share([u[1][n] for n in (u[2] | ({u[3]} if u[3] is not None else set()))], u[0]) for u in use]
    print("  places covered by the citations      " + paired(before, after, [group(u[0]) for u in use]))
    words = lambda u, ns: sum(len(u[1][n].text.split()) for n in ns)
    print(f"  cited words in the changed answers: {np.mean([words(u, u[2]) for u in changed]):.0f} -> {np.mean([words(u, u[2] | {u[3]}) for u in changed]):.0f}")


if __name__ == "__main__":
    main()
