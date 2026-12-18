import pytest

pytest.importorskip("sqlite_vec")
import library_retrieval as LR  # noqa: E402  (eval/ is on sys.path via conftest)
from audioqa.retrieval.store import Hit  # noqa: E402


def hit(rec, s, e, words=10):
    return Hit(1, f"{rec}#{s}", rec, s, e, " ".join(["w"] * words), 1.0, [])


Q_SINGLE = {"gold": {"A": [[10.0, 20.0]]}, "answerable": True}
Q_MULTI = {"gold": {"A": [[10.0, 20.0], [100.0, 110.0]]}, "answerable": True,
           "places": [{"meeting": "A", "span": [10.0, 20.0]}, {"meeting": "A", "span": [100.0, 110.0]}]}


def test_rank_metrics_and_ndcg():
    hits = [hit("B", 10, 20), hit("A", 8, 12), hit("A", 50, 60)]
    m = LR.question_metrics(hits, Q_SINGLE, n_rel_chunks=1)
    assert (m["r1"], m["r5"], m["r10"]) == (0, 1, 1)
    assert m["rr"] == pytest.approx(0.5)
    assert m["ndcg10"] == pytest.approx(1 / 1.5849625, rel=1e-4)  # 1 / log2(3), ideal DCG = 1
    assert m["rec_top1"] == 0 and m["rec_top5"] == 1


def test_word_budget_prefix():
    hits = [hit("A", 0, 1, 400), hit("A", 2, 3, 400), hit("A", 11, 15, 400)]
    m = LR.question_metrics(hits, Q_SINGLE, 1)
    # budget 600 words: prefix = hits[0] (400) + hits[1] (800 >= 600) -> relevant hit is third: not inside
    assert m["rb600"] == 0 and m["rb1200"] == 1


def test_all_places_needs_every_place():
    one = [hit("A", 9, 21), hit("A", 300, 310)]
    both = [hit("A", 9, 21), hit("A", 95, 105)]
    m1, m2 = LR.question_metrics(one, Q_MULTI, 2), LR.question_metrics(both, Q_MULTI, 2)
    assert (m1["all5"], m1["pr5"]) == (0, 0.5)
    assert (m2["all5"], m2["pr5"], m2["allb1200"]) == (1, 1.0, 1)


def test_public_question_one_place_any_interval():
    q = {"gold": {"A": [[0.0, 5.0], [50.0, 60.0]]}, "answerable": True}
    m = LR.question_metrics([hit("A", 52, 58)], q, 1)
    assert m["n_places"] == 1 and m["all5"] == 1 and m["r1"] == 1


def test_auroc():
    assert LR.auroc([0.9, 0.8], [0.1, 0.2]) == 1.0
    assert LR.auroc([0.5], [0.5]) == 0.5
    assert LR.auroc([], [1.0]) is None


def test_scope_of():
    assert LR.scope_of({"answerable": True, "gold": {"B": [], "A": []}, "meetings": ["A", "B"]}) == ["A", "B"]
    assert LR.scope_of({"answerable": False, "gold": {}, "meetings": ["A"]}) == ["A"]
    assert LR.scope_of({"answerable": False, "gold": {}, "meetings": []}) is None
