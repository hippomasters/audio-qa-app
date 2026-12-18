import pytest

sm = pytest.importorskip("speech_metrics")
pytest.importorskip("rapidfuzz")
pytest.importorskip("scipy")


def have_normaliser():
    try:
        sm.normalise("x")
        return True
    except Exception:
        return False


needs_norm = pytest.mark.skipif(not have_normaliser(), reason="Whisper normaliser file not in the local cache")


def test_edit_counts():
    r = sm.edit_counts("a b c d".split(), "a x c".split())
    assert (r["sub"], r["del"], r["ins"], r["errors"]) == (1, 1, 0, 2)
    assert r["wer"] == 0.5
    r = sm.edit_counts("a b".split(), "a b c d".split())
    assert (r["sub"], r["del"], r["ins"]) == (0, 0, 2)


@needs_norm
def test_normalisation_removes_fillers_and_case():
    assert sm.normalise("Uh, Mm-hmm. Okay, it's 5 percent!") == ["okay", "it", "is", "5%"]
    assert sm.wer("Okay, uh, go.", "okay go")["wer"] == 0.0


@needs_norm
def test_cpwer_matches_speakers_by_best_assignment():
    ref = {"A": "hello there my friend", "B": "good morning to you"}
    hyp = {"S9": "good morning to you", "S1": "hello there my friend"}  # labels swapped, text right
    assert sm.cpwer(ref, hyp)["errors"] == 0
    hyp_wrong = {"S1": "hello there my friend good morning to you"}  # one speaker for both
    r = sm.cpwer(ref, hyp_wrong)
    # 4 insertions for the matched speaker + 4 deletions for the unmatched speaker
    assert r["errors"] == 8 and r["ref_speakers"] == 2 and r["hyp_speakers"] == 1


@needs_norm
def test_cpwer_extra_hypothesis_speaker_counts_insertions():
    r = sm.cpwer({"A": "one two"}, {"X": "one two", "Y": "three"})
    assert r["errors"] == 1


def test_der_perfect_and_confusion():
    pytest.importorskip("pyannote.metrics")
    ref = sm.annotation_from_turns([("A", 0, 5), ("B", 5, 10)])
    same = sm.annotation_from_turns([("x", 0, 5), ("y", 5, 10)])
    assert sm.der(ref, same, (0, 10), collar=0.0)["der"] == pytest.approx(0.0)
    swapped = sm.annotation_from_turns([("x", 0, 5), ("x", 5, 10)])
    r = sm.der(ref, swapped, (0, 10), collar=0.0)
    assert r["der"] == pytest.approx(0.5) and r["confusion"] == pytest.approx(0.5)
    missing = sm.annotation_from_turns([("x", 0, 5)])
    assert sm.der(ref, missing, (0, 10), collar=0.0)["miss"] == pytest.approx(0.5)


@needs_norm
def test_speaker_accuracy_counts_only_matched_words():
    ref = sm.token_stream([("hello", 0, 1, "A"), ("big", 1, 2, "A"), ("world", 2, 3, "B")])
    hyp = sm.token_stream([("hello", 0, 1, "x"), ("world", 2, 3, "x")])  # "big" lost; "world" has the wrong speaker
    r = sm.speaker_accuracy(ref, hyp, {"A": "x", "B": "y"})
    assert (r["matched_words"], r["right_speaker"]) == (2, 1)


@needs_norm
def test_token_stream_drops_fillers_and_keeps_time():
    toks = sm.token_stream([("Uh", 0, 1, "A"), ("Okay", 1, 2, "A")])
    assert toks == [("okay", 1, 2, "A")]


@needs_norm
def test_deletion_profile_marks_overlap():
    ref = sm.token_stream([("yeah", 1.0, 1.4, "B"), ("and", 1.0, 1.5, "A"), ("then", 3.0, 3.5, "A")])
    hyp = sm.token_stream([("and", 1.0, 1.5, "A"), ("then", 3.0, 3.5, "A")])
    p = sm.deletion_profile(ref, hyp)
    assert p["unmatched_ref_tokens"] == 1 and p["unmatched_in_overlap"] == 1 and p["all_ref_in_overlap"] == 2
    assert p["top_unmatched"] == [("yeah", 1)]
