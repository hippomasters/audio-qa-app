"""How often is the second look of the outside package (its audioqa/check.py) right? Stored answers, the answer model only.

second_look_test.py pack  <app checkout> <audio-qa-context/eval/results> <answer_v2 folder> <items.json>   sandbox, no model
second_look_test.py run   <package checkout> <items.json> <out.jsonl> [--all] [--limit-s 8] [--host URL]   computer with Ollama
second_look_test.py score <items.json> <out.jsonl>                                                        sandbox, no model

`run` without --all takes 40 answers: a test of speed and of the setup on the laptop, not of quality. The full set goes to Kaggle; use
--limit-s 60 there, because a slow graphics card must not look like a bad check. A stopped run goes on where it was.
The items contain question text, so they must not go into the repository.

Fixed before any result, 2026-12-25:
- Answers: the stored answers of the current pipeline to the 575 development questions. The 462 confirmation questions are not read.
- Measure 1, sentences: GPT support of a sentence by its cited text under 1 is "weak" (runs/claims). A flag is a sentence in `unsupported`.
  Decision set: the test half of `check1`. PASS when balanced accuracy is 70 % or more and at least half of the flags are right.
  Our own checker had 67.5 % and 60.4 % there on the laptop. The other half is reported too: the package did not use it either.
- Measure 2, whole answer: "no" on an answered question that is labelled unanswerable is right, "no" on an answer with a GPT correctness
  mark of 1 or 2 is wrong. PASS with the same two limits. Wrong answers (mark 0) are only reported: the prompt forbids "no" for them.
- A check without a usable reply gives no warning, as in the application, and counts so. Its number is reported.
- Known limits: the labels come from GPT and from MISeD, not from people who checked each one; the check reads five passages, and the
  sentence marks are for the cited ones, so the marks against the full transcript are reported beside them.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import statistics
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

SEED, SMALL = 115, 40
OURS = 0.549   # threshold of our checker, run `check1`


def lines(path) -> list[dict]:
    return [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()]


def order(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def group(q: dict) -> str:
    return q["meetings"][0] if len(q["meetings"]) == 1 else "cross_or_unscoped"


def claim_sentences(text: str) -> list[str]:
    """The cut that the GPT marks use (answer_v2/claims.py)."""
    return [s.strip() for s in re.split(r"(?<=[.?!])[\"')\]]*\s+(?=[A-Z\"'(])", text.strip()) if s.strip()]


def spans(text: str, parts: list[str]) -> list[tuple[int, int]]:
    out, at = [], 0
    for p in parts:
        start = text.index(p, at)
        at = start + len(p)
        out.append((start, at))
    return out


def pack(app: Path, context: Path, v2: Path, out: Path) -> None:
    questions = {q["id"]: q for q in lines(app / "eval/questions/test_v3.jsonl")}
    saved = json.loads((app / "eval/results/final/retrieval.json").read_text())["rows"]
    held = set(json.loads((context / "refusalconfirm/data/lever_manifest.json").read_text())["ids"])
    rows = {r["id"]: r for n in (0, 1) for r in lines(context / f"refusal/cloud/settings-{n}.jsonl") if r["arm"] == "base" and r["answerable"]}
    if held & set(rows):
        raise SystemExit("confirmation questions in the answers")
    marks = {(r["id"], r["sig"]): r["scores"] for r in lines(v2 / "runs/judge.jsonl")}
    key = json.loads((v2 / "runs/claims/key.json").read_text())
    ours = {r["id"]: r["p"] for r in lines(v2 / "runs/checklap/marked.jsonl")}
    groups = sorted({group(questions[k["id"]]) for k in key.values()}, key=lambda g: order("check1" + g))
    choice = set(groups[::2])
    claims = {key[x["id"]]["id"]: x for x in lines(v2 / "runs/claims/scores.jsonl") if key[x["id"]]["arm"] == "base"}
    items = []
    for i, r in rows.items():
        q, sentences = questions[i], []
        mark = marks.get((i, order(json.dumps([r["answer"], [c["text"] for c in r["cited"]]]))))
        if x := claims.get(i):
            parts = claim_sentences(r["answer"])
            assert len(parts) == len(x["c"]), i
            sentences = [{"span": s, "cited": c, "full": t, "ours": ours.get(f"{x['id']}.{n}")}
                         for n, (s, c, t) in enumerate(zip(spans(r["answer"], parts), x["c"], x["t"]), 1)]
        kind = "unanswerable" if not q["answerable"] else None if mark is None else "good" if mark[0] else "wrong"
        if kind or sentences:
            hits = {h["chunk_id"]: h for h in saved[i]["hits"]}
            items.append({"id": i, "question": q["question"], "answer": r["answer"], "kind": kind, "group": group(q), "sentences": sentences,
                          "half": "choice" if group(q) in choice else "test",
                          "hits": [{k: hits[c][k] for k in ("chunk_id", "recording_id", "start", "end", "text", "turns")} for c in r["prompt_chunks"]]})
    speakers = {}
    for m in sorted({h["recording_id"] for x in items for h in x["hits"]}):
        found = {s["speaker"] for s in json.loads((app / f"eval/results/transcripts_library/{m}.json").read_text())["segments"]}
        speakers[m] = {s: f"Speaker {n}" for n, s in enumerate(sorted(found), 1)}
    out.write_text(json.dumps({"labels": speakers, "items": items}))
    kinds = [x["kind"] for x in items]
    print(f"answers {len(items)}:", {k: kinds.count(k) for k in ("unanswerable", "good", "wrong", None)},
          "| marked sentences", sum(len(x["sentences"]) for x in items), "| test half", sum(len(x["sentences"]) for x in items if x["half"] == "test"))


def chosen(items: list[dict], everything: bool) -> list[dict]:
    items = sorted(items, key=lambda x: order("second look" + x["id"]))
    if everything:
        return items
    first = [x for x in items if x["kind"] == "unanswerable"][: SMALL // 2]
    return first + [x for x in items if x["half"] == "test" and x["sentences"]][: SMALL - len(first)]


def run(package: Path, items: Path, out: Path, everything: bool, limit_s: float, host: str) -> None:
    sys.path.insert(0, str(package))
    from audioqa import check, lc
    from audioqa.app import ollama

    data = json.loads(items.read_text())
    todo = chosen(data["items"], everything)
    done = {r["id"] for r in lines(out)} if out.exists() else set()
    make = lambda timeout: lc.make_chat(ollama.ANSWER_MODEL, host, num_ctx=ollama.CONTEXT_TOKENS, max_tokens=check.MAX_TOKENS,
                                        presence_penalty=0.0, timeout=timeout)
    make(None).invoke("Say yes.")   # load the model outside of the measured time and of the limit
    chat = make(limit_s)
    seconds = []
    with open(out, "a") as f:
        for x in todo:
            if x["id"] in done:
                continue
            hits = [SimpleNamespace(**h) for h in x["hits"]]
            labels = {h.recording_id: data["labels"][h.recording_id] for h in hits}
            t = time.perf_counter()
            result = check.check(chat, x["question"], hits, {r: r for r in labels}, labels, x["answer"], limit_s)
            seconds.append(time.perf_counter() - t)
            parts = check.sentences(x["answer"])
            at = np.cumsum([0, *map(len, parts)])
            flags = [] if result is None else [[int(at[n]), int(at[n + 1])] for n, p in enumerate(parts) if p.strip() in result.unsupported]
            f.write(json.dumps({"id": x["id"], "usable": result is not None, "answered": result and result.answered,
                                "missing": result and result.missing, "flags": flags, "s": round(seconds[-1], 3)}) + "\n")
            f.flush()
            if len(seconds) == 5:
                print(f"about {statistics.median(seconds) * (len(todo) - len(done)) / 60:.0f} minutes for {len(todo) - len(done)} answers", flush=True)
    print("RUN_COMPLETE", len(todo), "answers, median seconds", round(statistics.median(seconds), 2) if seconds else "-")


def rates(flag: np.ndarray, bad: np.ndarray) -> np.ndarray:
    """Balanced accuracy, bad ones found, false alarms, flags that are right."""
    nan = float("nan")
    found = flag[bad].mean() if bad.any() else nan
    false = flag[~bad].mean() if (~bad).any() else nan
    return np.array([(found + 1 - false) / 2, found, false, bad[flag].mean() if flag.any() else nan])


def draws(groups: np.ndarray, n: int = 2000):
    names = np.unique(groups)
    where = {g: np.flatnonzero(groups == g) for g in names}
    rng = np.random.default_rng(SEED)
    for _ in range(n):
        yield np.concatenate([where[g] for g in rng.choice(names, len(names))])


def report(title: str, rows: list[tuple[bool, bool, str]]) -> bool | None:
    if not rows:
        print(f"{title}: no data")
        return None
    flag, bad, groups = (np.array(v) for v in zip(*rows))
    now = rates(flag, bad)
    lo, hi = np.nanquantile([rates(flag[ix], bad[ix]) for ix in draws(groups)], [.025, .975], axis=0)
    small = " (n < 30)" if min(bad.sum(), (~bad).sum()) < 30 else ""
    print(f"{title}: n={len(bad)}, bad {bad.sum()}, flags {flag.sum()}{small}")
    print("   " + ", ".join(f"{t} {100 * v:.1f} [{100 * a:.1f}, {100 * b:.1f}]" for t, v, a, b in zip(("balanced", "found", "false alarms", "flags right"), now, lo, hi)))
    return bool(now[0] >= .7 and now[3] >= .5)


def score(items: Path, out: Path) -> None:
    results = {r["id"]: r for r in lines(out)}
    seen = [x for x in json.loads(items.read_text())["items"] if x["id"] in results]
    seconds = sorted(r["s"] for r in results.values())
    print(f"answers {len(seen)}, no usable reply {sum(not r['usable'] for r in results.values())}, "
          f"seconds: median {statistics.median(seconds):.2f}, 9 of 10 under {seconds[int(.9 * len(seconds))]:.2f}")

    def flagged(x: dict, s: dict) -> bool:
        a, b = s["span"]
        return any(min(b, d) - max(a, c) > .5 * min(b - a, d - c) for c, d in results[x["id"]]["flags"])

    sentences = [(x, s) for x in seen for s in x["sentences"]]
    verdict = None
    for half in ("test", "choice"):
        part = [(x, s) for x, s in sentences if x["half"] == half]
        passed = report(f"sentences, {half} half, support by the cited text", [(flagged(x, s), s["cited"] < 1, x["group"]) for x, s in part])
        verdict = passed if half == "test" else verdict
        both = [(x, s) for x, s in part if s["ours"] is not None]
        if both:
            report("   our checker on the same sentences", [(s["ours"] < OURS, s["cited"] < 1, x["group"]) for x, s in both])
            new, own, bad = (np.array(v) for v in zip(*[(flagged(x, s), s["ours"] < OURS, s["cited"] < 1) for x, s in both]))
            diff = [rates(new[ix], bad[ix])[0] - rates(own[ix], bad[ix])[0] for ix in draws(np.array([x["group"] for x, _ in both]))]
            lo, hi = np.nanquantile(diff, [.025, .975])
            print(f"   second look minus our checker, balanced: {100 * (rates(new, bad)[0] - rates(own, bad)[0]):+.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}]")
    report("sentences, all, support by the full transcript", [(flagged(x, s), s["full"] < 1, x["group"]) for x, s in sentences])
    no = lambda x: results[x["id"]]["answered"] == "no"
    whole = report("whole answer, \"no\"", [(no(x), x["kind"] == "unanswerable", x["group"]) for x in seen if x["kind"] in ("unanswerable", "good")])
    wrong = [no(x) for x in seen if x["kind"] == "wrong"]
    print(f"wrong answers with \"no\": {sum(wrong)} of {len(wrong)} (only reported)")
    everything = len(seen) == len(json.loads(items.read_text())["items"])
    say = lambda v: "no data" if v is None else "PASS" if v else "FAIL"
    print(f"limits, balanced 70 and half of the flags right: sentences {say(verdict)}, whole answer {say(whole)}" if everything
          else "A part of the answers: this is a test of the setup and the speed, not a result.")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("pack")
    for name in ("app", "context", "v2", "items"):
        p.add_argument(name, type=Path)
    p = sub.add_parser("run")
    for name in ("package", "items", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--all", action="store_true")
    p.add_argument("--limit-s", type=float, default=8.0)
    p.add_argument("--host", default="http://127.0.0.1:11434")
    p = sub.add_parser("score")
    for name in ("items", "out"):
        p.add_argument(name, type=Path)
    a = ap.parse_args()
    if a.cmd == "pack":
        pack(a.app, a.context, a.v2, a.items)
    elif a.cmd == "run":
        run(a.package, a.items, a.out, a.all, a.limit_s, a.host)
    else:
        score(a.items, a.out)


if __name__ == "__main__":
    main()
