import json
from pathlib import Path

import pytest

pytest.importorskip("sqlite_vec")
import retrieval_eval as RE  # noqa: E402  (eval/ is on sys.path via conftest)
from audioqa.retrieval.store import Hit  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


def hit(rec, s, e, text="a b c"):
    return Hit(1, f"{rec}#0", rec, s, e, text, 1.0, [])


def test_overlap_and_relevance():
    assert RE.overlap(0, 10, 5, 20) == 5
    assert RE.overlap(0, 1, 2, 3) == 0
    gold = {"A": [[10.0, 20.0]]}
    assert RE.is_relevant(hit("A", 19.0, 30.0), gold)
    assert not RE.is_relevant(hit("A", 20.1, 30.0), gold)       # touches only after the gold span
    assert not RE.is_relevant(hit("B", 10.0, 20.0), gold)       # other recording
    assert not RE.is_relevant(hit("A", 19.8, 30.0), gold)       # overlap 0.2 s < 0.3 s minimum


def test_question_metrics_ranks():
    gold = {"A": [[10.0, 20.0]]}
    q = {"gold": gold}
    hits = [hit("A", 0, 5), hit("A", 8, 12), hit("A", 50, 60)]
    m = RE.question_metrics(hits, q)
    assert (m["r1"], m["r5"], m["r10"]) == (0, 1, 1)
    assert m["rr"] == pytest.approx(0.5) and m["first_rank"] == 2
    assert RE.question_metrics([hit("A", 0, 1)], q)["rr"] == 0.0


def test_gold_coverage_union():
    gold = {"A": [[0.0, 10.0]]}
    hits = [hit("A", 0, 4), hit("A", 3, 6)]  # union 0-6
    assert RE.gold_coverage(hits, gold) == pytest.approx(0.6)
    assert RE.gold_coverage([], gold) == 0.0


def test_budget_recall_counts_words():
    gold = {"A": [[100.0, 110.0]]}
    misses = [hit("A", i * 10, i * 10 + 5, "w " * 100) for i in range(3)]   # 100 words each
    rel = hit("A", 100, 110, "x " * 10)
    assert RE.budget_recall(misses + [rel], gold, 400) == 1   # relevant is reached before the budget ends
    assert RE.budget_recall(misses + [rel], gold, 150) == 0   # budget used up after two misses
    assert RE.budget_recall([], gold, 100) == 0


def test_auroc():
    assert RE.auroc([0.9, 0.8], [0.1, 0.2]) == 1.0
    assert RE.auroc([0.1], [0.9]) == 0.0
    assert RE.auroc([0.5], [0.5]) == 0.5
    assert RE.auroc([], [0.5]) is None


def test_aggregate_empty_and_means():
    assert RE.aggregate([]) == {"n": 0}
    rows = [{"r1": 1, "r5": 1, "r10": 1, "rr": 1.0, "cov5": 0.5, "words5": 100},
            {"r1": 0, "r5": 1, "r10": 1, "rr": 0.5, "cov5": 0.0, "words5": 300}]
    a = RE.aggregate(rows)
    assert a["R@1"] == 0.5 and a["MRR"] == 0.75 and a["words@5"] == 200


# ---- question set integrity (needs the generated files)
Q = ROOT / "eval/questions/retrieval_dev.jsonl"


@pytest.mark.skipif(not Q.exists(), reason="question set not built")
def test_question_set_shape():
    qs = [json.loads(l) for l in Q.read_text().splitlines()]
    assert len({q["id"] for q in qs}) == len(qs)
    own = [q for q in qs if q["source"] == "own"]
    for m in ("EN2002a", "ES2004a", "IS1009a", "TS3003a"):
        per = [q for q in own if q["meetings"] == [m] and not q["cross"]]
        assert len(per) >= 10 and sum(1 for q in per if not q["answerable"]) >= 3
    assert any(q["cross"] for q in own)
    assert all(q["status"] == "AI-drafted, needs Aditya spot-check" for q in own)
    for q in qs:
        if q["answerable"]:
            assert q["gold"] and all(e > s for ivs in q["gold"].values() for s, e in ivs), q["id"]
        else:
            assert q["gold"] == {}
    assert not any(q["source"] == "meetingqa" for q in qs)


REF_MEETINGS = ("EN2002a", "ES2004a", "IS1009a", "TS3003a")


@pytest.mark.skipif(not Q.exists(), reason="question set not built")
@pytest.mark.skipif(not all((ROOT / f"eval/data/{m}/reference.json").exists() for m in REF_MEETINGS),
                    reason="AMI reference files are not in Git; build them with eval/prepare_data.py")
def test_own_quotes_found_in_reference():
    ref = {m: json.loads((ROOT / f"eval/data/{m}/reference.json").read_text()) for m in REF_MEETINGS}
    from build_own_questions import norm

    for q in (json.loads(l) for l in Q.read_text().splitlines()):
        if q["source"] != "own" or not q["answerable"]:
            continue
        for m, ev in q["evidence"].items():
            seg = next(s for s in ref[m]["segments"] if s["id"] == ev["segment_id"])
            assert norm(ev["quote"]) in norm(seg["text"])
            assert [seg["start"], seg["end"]] in q["gold"][m]
