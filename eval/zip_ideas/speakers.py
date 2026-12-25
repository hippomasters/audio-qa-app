"""Idea 1: align.settle_overlaps on the 60 library meetings, before and after (CPU).

python eval/zip_ideas/speakers.py <checkout with settle_overlaps> <app checkout with the data>
Needs the Whisper normaliser: AQA_NORM_PY (english_normalizer.py) and AQA_NORM_JSON (normalizer.json).
"""
import importlib.util
import json
import os
import random
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

NEW, APP = Path(sys.argv[1]), Path(sys.argv[2])
sys.path[:0] = [str(NEW), str(NEW / "eval")]
DEV = {"ES2004a", "IS1009a", "TS3003a", "EN2002a"}


def metrics():
    import speech_metrics as sm

    spec = importlib.util.spec_from_file_location("english_normalizer", os.environ["AQA_NORM_PY"])
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    norm = module.EnglishTextNormalizer(json.loads(Path(os.environ["AQA_NORM_JSON"]).read_text()))
    sm._normalizer = lambda: norm
    return sm


def score(sm, ref_words, words, span):
    inside = [w for w in words if span[0] <= (w.start + w.end) / 2 <= span[1]]
    ref, hyp = {}, {}
    for w in ref_words:
        ref.setdefault(w["spk"], []).append(w["w"])
    for w in inside:
        hyp.setdefault(w.speaker, []).append(w.text)
    c = sm.cpwer({k: " ".join(v) for k, v in ref.items()}, {k: " ".join(v) for k, v in hyp.items()})
    a = sm.speaker_accuracy(sm.token_stream([(w["w"], w["s"], w["e"], w["spk"]) for w in ref_words]),
                            sm.token_stream([(w.text, w.start, w.end, w.speaker) for w in inside]), c["mapping"])
    return [c["ref_words"], c["errors"], a["matched_words"], a["right_speaker"]], c["mapping"]


def meeting(m):
    from audioqa.align import Turn, assign_speakers, repair_sentences, settle_overlaps, speech_per_word
    from audioqa.transcript import Word

    sm = metrics()
    d = json.loads((APP / f"eval/results/transcripts_library/{m}.json").read_text())
    ref = json.loads((APP / f"eval/data/{m}/reference.json").read_text())
    ref_words = sorted(ref["words"], key=lambda w: (w["s"], w["e"]))
    rttm = [x.split() for x in (APP / f"eval/data/{m}/reference.rttm").read_text().splitlines()]
    span = min(float(p[3]) for p in rttm), max(float(p[3]) + float(p[4]) for p in rttm)
    turns = [Turn(**t) for t in d["turns"]]
    raw = [w for s in d["segments"] for w in s["words"]]
    first = assign_speakers([Word(w["text"], w["start"], w["end"]) for w in raw], turns)
    settled = settle_overlaps(first, turns)
    arms = {"stored": [Word(**w) for w in raw], "none": first, "settle only": settled, "before": repair_sentences(first), "after": repair_sentences(settled)}
    rows, maps = {}, {}
    for name, words in arms.items():
        rows[name], maps[name] = score(sm, ref_words, words, span)
    tied = [len([s for s in o.values() if s > max(o.values()) - 0.01]) > 1 if o else False
            for o in speech_per_word(first, sorted(turns, key=lambda t: (t.start, t.end)))]
    changed = [i for i, (a, b) in enumerate(zip(arms["before"], arms["after"])) if a.speaker != b.speaker]
    runs = []
    for i in changed:
        if runs and i - runs[-1][-1] <= 1:
            runs[-1].append(i)
        else:
            runs.append([i])
    back = {v: k for k, v in maps["before"].items() if v}
    places = []
    for r in runs:
        lo, hi = max(0, r[0] - 12), min(len(first), r[-1] + 13)
        t0, t1 = first[r[0]].start, first[r[-1]].end
        said = lambda words: " ".join(f"{'*' if i in set(r) else ''}{back.get(words[i].speaker, words[i].speaker)}:{words[i].text}" for i in range(lo, hi))
        places.append({"meeting": m, "at": round(t0, 1), "before": said(arms["before"]), "after": said(arms["after"]),
                       "reference": " ".join(f"{w['spk']}:{w['w']}" for w in ref_words if w["e"] > t0 - 3 and w["s"] < t1 + 3)})
    return m, rows, {"words": len(first), "tied": sum(tied), "changed": len(changed)}, places


def interval(before, after, groups, top, bottom, seed=115):
    names, ix = np.unique(groups, return_inverse=True)
    one = lambda x: np.stack([np.bincount(ix, weights=x[:, c]) for c in (top, bottom)], 1)
    b, a = one(before), one(after)
    draws = np.random.default_rng(seed).integers(0, len(names), (4000, len(names)))
    rate = lambda x: x[draws].sum(1)[:, 0] / x[draws].sum(1)[:, 1]
    point = after[:, top].sum() / after[:, bottom].sum() - before[:, top].sum() / before[:, bottom].sum()
    return 100 * point, *(100 * np.quantile(rate(a) - rate(b), [.025, .975])), len(names)


def main():
    ids = sorted(p.stem for p in (APP / "eval/results/transcripts_library").glob("*.json"))
    with ProcessPoolExecutor(8) as ex:
        out = list(ex.map(meeting, ids))
    if len(sys.argv) > 3:
        Path(sys.argv[3]).write_text(json.dumps(out))
    for label, keep in (("test, 56 meetings", lambda m: m not in DEV), ("development, 4 meetings", lambda m: m in DEV)):
        part = [o for o in out if keep(o[0])]
        x = {a: np.array([o[1][a] for o in part], float) for a in out[0][1]}
        groups = [o[0][:6] for o in part]
        print(f"\n{label}: words {sum(o[2]['words'] for o in part)}, equal overlap {sum(o[2]['tied'] for o in part)}, changed {sum(o[2]['changed'] for o in part)}")
        for a, v in x.items():
            n, e, k, r = v.sum(0)
            print(f"  {a:12s} cpWER {100 * e / n:.2f} %, right speaker {100 * r / k:.2f} % ({r:.0f} of {k:.0f})")
        for base, new in (("before", "after"), ("none", "settle only")):
            for name, c, sign in (("cpWER", (1, 0), -1), ("right speaker", (3, 2), 1)):
                d, lo, hi, g = interval(x[base], x[new], groups, *c)
                rate = sign * (x[new][:, c[0]] / x[new][:, c[1]] - x[base][:, c[0]] / x[base][:, c[1]])
                print(f"  {base} -> {new}: {name} {d:+.3f} points [{lo:+.3f}, {hi:+.3f}], {g} groups; meetings better {(rate > 0).sum()}, worse {(rate < 0).sum()}, same {(rate == 0).sum()}")
    places = [p for o in out if o[0] not in DEV for p in o[3]]
    print(f"\n{len(places)} changed places in the test meetings; 15 of them:")
    for p in random.Random(115).sample(places, min(15, len(places))):
        print(f"\n{p['meeting']} {p['at']} s\n  before    {p['before']}\n  after     {p['after']}\n  reference {p['reference']}")


if __name__ == "__main__":
    main()
