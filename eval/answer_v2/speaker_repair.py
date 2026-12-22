"""Test sentence-based speaker repair on the 60 library transcripts: words with the right speaker, before and after.

A simple word normaliser is used (lower case, no punctuation, no filler), so absolute values differ a little from SPEECH.md.
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
from rapidfuzz.distance import Levenshtein
from scipy.optimize import linear_sum_assignment

APP = Path(sys.argv[1])
FILL = {"uh", "um", "mm", "hmm", "mmm", "mhm", "erm", "hm"}


def norm(w):
    return [x for x in re.findall(r"[a-z0-9]+", w.lower().replace("'", "")) if x not in FILL]


def sentences(words):
    cur = []
    for w in words:
        if cur and w["start"] - cur[-1]["end"] > 1.0:
            yield cur; cur = []
        cur.append(w)
        if re.search(r"[.?!]$", w["text"]):
            yield cur; cur = []
    if cur:
        yield cur


def majority(words, share, max_moved):
    out = []
    for s in sentences(words):
        t = {}
        for w in s:
            t[w["speaker"]] = t.get(w["speaker"], 0) + 1
        best = max(t, key=t.get)
        if len(t) > 1 and t[best] / len(s) >= share and len(s) - t[best] <= max_moved:
            s = [{**w, "speaker": best} for w in s]
        out += s
    return out


def edges(words, n):
    """Only the first or last n words of a sentence move, and only to the speaker who has the rest of it."""
    out = []
    for s in sentences(words):
        sp = [w["speaker"] for w in s]
        runs = [i for i in range(1, len(sp)) if sp[i] != sp[i - 1]]
        if len(runs) == 1:
            k = runs[0]
            if k <= n and len(s) - k > k:
                s = [{**w, "speaker": sp[-1]} for w in s]
            elif len(s) - k <= n and k > len(s) - k:
                s = [{**w, "speaker": sp[0]} for w in s]
        elif len(runs) == 2 and sp[0] == sp[-1] and runs[1] - runs[0] <= n:
            s = [{**w, "speaker": sp[0]} for w in s]
        out += s
    return out


def score(ref, words):
    R = [(x, w["spk"]) for w in ref for x in norm(w["w"])]; H = [(x, w["speaker"]) for w in words for x in norm(w["text"])]
    rs, hs = sorted({s for _, s in R}), sorted({s for _, s in H}); m = max(len(rs), len(hs)); cost = np.zeros((m, m))
    for i in range(m):
        for j in range(m):
            cost[i, j] = Levenshtein.distance([x for x, s in R if i < len(rs) and s == rs[i]], [x for x, s in H if j < len(hs) and s == hs[j]])
    a, b = linear_sum_assignment(cost); mp = {rs[i]: hs[j] for i, j in zip(a, b) if i < len(rs) and j < len(hs)}
    ok = n = 0
    for op in Levenshtein.opcodes([x for x, _ in R], [x for x, _ in H]):
        if op.tag == "equal":
            for k in range(op.src_end - op.src_start):
                n += 1; ok += mp.get(R[op.src_start + k][1]) == H[op.dest_start + k][1]
    return len(R), cost[a, b].sum(), n, ok


VAR = {"now": lambda w: w, "maj60_3": lambda w: majority(w, .6, 3), "maj60_5": lambda w: majority(w, .6, 5), "maj50_10": lambda w: majority(w, .5, 10), "maj75_5": lambda w: majority(w, .75, 5), "edge2": lambda w: edges(w, 2), "edge3": lambda w: edges(w, 3)}
files = sorted((APP / "eval/results/transcripts_library").glob("*.json")); res = {v: [] for v in VAR}
for f in files:
    d = json.loads(f.read_text()); words = sorted((w | {"speaker": w.get("speaker") or s["speaker"]} for s in d["segments"] for w in s["words"]), key=lambda w: (w["start"], w["end"]))
    ref = sorted(json.loads((APP / f"eval/data/{f.stem}/reference.json").read_text())["words"], key=lambda w: (w["s"], w["e"]))
    for v, fn in VAR.items():
        res[v].append(score(ref, fn(words)))
b = np.array(res["now"], float)
for v in VAR:
    a = np.array(res[v], float); line = f"{v:9s}"
    for name, ix in (("tune", slice(0, None, 2)), ("test", slice(1, None, 2))):
        line += f" | {name}: right speaker {100 * a[ix, 3].sum() / a[ix, 2].sum():.2f} cpWER {100 * a[ix, 1].sum() / a[ix, 0].sum():.2f} better/worse {int((a[ix, 1] < b[ix, 1]).sum())}/{int((a[ix, 1] > b[ix, 1]).sum())}"
    print(line)
