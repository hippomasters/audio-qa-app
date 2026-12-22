"""Build complete prompts for the Kaggle runner. One line per (question, context); arms are (model, context, prompt).

python build.py <name> <question set: dev300 | dev575 | heldout> <arms json>
Output: runs/<name>/data/{contexts.jsonl,jobs.jsonl,manifest.json} (not in git: contains question text)
"""
import hashlib
import json
import sys
import types
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
if "audioqa" not in sys.modules:
    pk = types.ModuleType("audioqa"); pk.__path__ = [str(ROOT / "audioqa")]; sys.modules["audioqa"] = pk
sys.path.insert(0, str(Path(__file__).parent))
import prompts  # noqa: E402

from audioqa import context as cx  # noqa: E402

APP = ROOT.parent / "audio-qa-app"; CTX = ROOT.parent / "audio-qa-context/eval/results"
RUNS = Path(__file__).parent / "runs"
BUDGET = 13_500


def lines(p):
    return [json.loads(x) for x in open(p)]


def questions():
    return {q["id"]: q for q in lines(APP / "eval/questions/test_v3.jsonl")}


def question_set(name):
    dev = json.loads((CTX / "levers/data/lever_manifest.json").read_text())["ids"]
    held = json.loads((CTX / "refusalconfirm/data/lever_manifest.json").read_text())["ids"]
    assert len(dev) == 575 and len(held) == 462 and not set(dev) & set(held)
    order = sorted(dev, key=lambda i: hashlib.sha256(("answer-v2:" + i).encode()).digest())
    return {"dev300": order[:300], "dev575": order, "heldout": held}[name]


def hit(h):
    return SimpleNamespace(**h)


def transcript(rid, cache={}):
    if rid not in cache:
        cache[rid] = json.loads((APP / f"eval/results/transcripts_library/{rid}.json").read_text())["segments"]
    return cache[rid]


def top_blocks(hits, k):
    return cx.blocks_from_hits([hit(h) for h in hits[:k]])


def fit_blocks(scope, hits, budget=BUDGET):
    """The full recordings when they fit, else the best passages of the pool up to the budget."""
    if scope:
        full = [b for r in scope for b in cx.make_blocks(transcript(r), r)]
        if cx.estimate_tokens(cx.render(full)) <= budget:
            return full, "full"
    return cx.fit_passages([hit(h) for h in hits], budget), "passages"


def contexts(q, row):
    fit, mode = fit_blocks(row["scope"], row["hits"])
    return {"k5": (top_blocks(row["hits"], 5), "passages"), "fit": (fit, mode)}


def main(name, qset, arms):
    out = RUNS / name / "data"; out.mkdir(parents=True)
    Q = questions(); R = json.loads((APP / "eval/results/final/retrieval.json").read_text())["rows"]
    ids = question_set(qset); need = {a["context"] for a in arms}; stats = {}
    with open(out / "contexts.jsonl", "w") as f:
        for i in ids:
            for c, (blocks, mode) in contexts(Q[i], R[i]).items():
                if c in need:
                    text = cx.render(blocks)
                    stats.setdefault(c, []).append((cx.estimate_tokens(text), mode))
                    f.write(json.dumps({"id": i, "context": c, "mode": mode, "group": "+".join(sorted({b.recording_id for b in blocks})),
                                        "question": Q[i]["question"], "text": text,
                                        "blocks": [{"recording_id": b.recording_id, "start": b.start, "end": b.end, "text": b.text} for b in blocks]}) + "\n")
    for a in arms:
        a.setdefault("options", {}); a.setdefault("num_ctx", 16384 if a["context"] == "fit" else 8192); a.setdefault("num_predict", 700)
        a["system"], a["schema"] = prompts.SYSTEM[a["prompt"]], prompts.SCHEMA[a["prompt"]]
    man = {"ids": ids, "set": qset, "arms": arms, "contexts_sha256": hashlib.sha256((out / "contexts.jsonl").read_bytes()).hexdigest()}
    (out / "manifest.json").write_text(json.dumps(man, indent=1))
    for c, v in stats.items():
        t = sorted(x[0] for x in v); print(c, "n", len(v), "tokens median", t[len(t) // 2], "p95", t[int(.95 * len(t))], "max", t[-1], "full:", sum(x[1] == "full" for x in v))
    print("contexts MB", (out / "contexts.jsonl").stat().st_size / 1e6)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], json.loads(Path(sys.argv[3]).read_text()))