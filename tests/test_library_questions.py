import pytest

import build_test_questions as BT  # eval/ is on sys.path via conftest


def make_refs(segments_by_meeting):
    refs = BT.Refs()
    for m, segs in segments_by_meeting.items():
        r = {"segments": [{"id": f"{m}-{i:04d}", "speaker": sp, "role": role, "start": s, "end": e, "text": t}
                          for i, (sp, role, s, e, t) in enumerate(segs)]}
        refs.ref[m] = r
        refs.segnorm[m] = [BT.norm(x["text"]) for x in r["segments"]]
        refs.fulltext[m] = " " + " ".join(refs.segnorm[m]) + " "
    return refs


SEGS = {
    "ES2007b": [
        ("A", "PM", 10.0, 20.0, "Um the selling price is twenty five Euros I think."),
        ("B", "ID", 22.0, 30.0, "I would use a rubber case because it does not break."),
        ("C", "ME", 40.0, 55.0, "And the batteries should be cheap, so basic batteries."),
        ("A", "PM", 200.0, 215.0, "We decided on a rubber case after all, so that is fixed."),
        ("B", "ID", 600.0, 610.0, "The production cost is twelve fifty and no more."),
    ],
    "ES2007c": [("A", "PM", 5.0, 15.0, "The selling price is still twenty five Euros for sure.")],
}
LIB = {"ES2007b", "ES2007c"}


def item(**kw):
    base = {"type": "multi_place", "meeting": "ES2007b", "question": "Q?", "answer": "A.", "places": []}
    base.update(kw)
    return base


def test_norm_drops_punctuation_underscores_and_braces():
    assert BT.norm("Um, F_ eight {vocalsound} Euros-ok!") == "um f eight euros ok"


def test_locate_finds_unique_quote_near_time():
    refs = make_refs(SEGS)
    seg, err = BT.locate(refs, "ES2007b", "selling price is twenty five Euros", 12.0)
    assert err is None and seg["id"] == "ES2007b-0000"
    seg, err = BT.locate(refs, "ES2007b", "selling price is twenty five Euros", 500.0)
    assert seg is None and "not found near" in err
    _, err = BT.locate(refs, "ES2007b", "too short", 12.0)
    assert "too short" in err


def test_multi_place_ok_and_role_checked():
    refs = make_refs(SEGS)
    good = item(places=[
        {"label": "a", "quotes": [{"text": "selling price is twenty five Euros", "near": 12, "role": "PM"}]},
        {"label": "b", "quotes": [{"text": "decided on a rubber case after all", "near": 205, "role": "PM"}]}],
        roles_in_answer=["PM"])
    row, errs = BT.check_item(refs, good, LIB)
    assert not errs and row["n_places"] == 2 and row["gold"]["ES2007b"] == [[10.0, 20.0], [200.0, 215.0]]
    bad = item(places=[
        {"label": "a", "quotes": [{"text": "selling price is twenty five Euros", "near": 12, "role": "ME"}]},
        {"label": "b", "quotes": [{"text": "decided on a rubber case after all", "near": 205, "role": "PM"}]}])
    _, errs = BT.check_item(refs, bad, LIB)
    assert any("AMI label" in e for e in errs)


def test_places_closer_than_60s_and_dev_meeting_rejected():
    refs = make_refs(SEGS)
    close = item(places=[
        {"label": "a", "quotes": [{"text": "selling price is twenty five Euros", "near": 12, "role": "PM"}]},
        {"label": "b", "quotes": [{"text": "would use a rubber case because it does not break", "near": 25, "role": "ID"}]}])
    _, errs = BT.check_item(refs, close, LIB)
    assert any("closer than 60 s" in e for e in errs)
    refs2 = make_refs({"ES2004a": SEGS["ES2007b"]})
    dev = item(meeting="ES2004a", places=[{"meeting": "ES2004a", "quotes": [{"text": "selling price is twenty five Euros", "near": 12, "role": "PM"}]}] * 2)
    _, errs = BT.check_item(refs2, dev, {"ES2004a"})
    assert any("dev meeting" in e for e in errs)


def test_answer_roles_must_be_supported_by_quotes():
    refs = make_refs(SEGS)
    it = item(places=[
        {"label": "a", "quotes": [{"text": "selling price is twenty five Euros", "near": 12, "role": "PM"}]},
        {"label": "b", "quotes": [{"text": "production cost is twelve fifty and no more", "near": 605, "role": "ID"}]}],
        roles_in_answer=["PM", "ME"])
    _, errs = BT.check_item(refs, it, LIB)
    assert any("no quote of the item supports" in e for e in errs)


def test_multi_turn_needs_three_lines_and_span():
    refs = make_refs(SEGS)
    it = item(type="multi_turn", places=[{"label": "x", "quotes": [
        {"text": "selling price is twenty five Euros", "near": 12, "role": "PM"},
        {"text": "would use a rubber case because it does not break", "near": 25, "role": "ID"}]}])
    _, errs = BT.check_item(refs, it, LIB)
    assert any(">= 3 different segments" in e for e in errs)


def test_cross_needs_two_meetings():
    refs = make_refs(SEGS)
    one = item(type="cross", meeting=None, places=[
        {"meeting": "ES2007b", "quotes": [{"text": "selling price is twenty five Euros", "near": 12, "role": "PM"}]}])
    _, errs = BT.check_item(refs, one, LIB)
    assert any(">= 2 meetings" in e for e in errs)
    two = item(type="cross", meeting=None, roles_in_answer=["PM"], places=[
        {"meeting": "ES2007b", "quotes": [{"text": "selling price is twenty five Euros", "near": 12, "role": "PM"}]},
        {"meeting": "ES2007c", "quotes": [{"text": "selling price is still twenty five Euros for sure", "near": 6, "role": "PM"}]}])
    row, errs = BT.check_item(refs, two, LIB)
    assert not errs and row["cross"] and set(row["gold"]) == {"ES2007b", "ES2007c"}


def test_unanswerable_absent_terms_checked_over_whole_library():
    refs = make_refs(SEGS)
    ok = {"type": "unanswerable", "question": "What colour?", "absent": ["turquoise"], "related_meeting": "ES2007b"}
    row, errs = BT.check_item(refs, ok, LIB)
    assert not errs and row["answerable"] is False and row["gold"] == {}
    bad = dict(ok, absent=["rubber"])
    _, errs = BT.check_item(refs, bad, LIB)
    assert any("occurs in" in e for e in errs)
    _, errs = BT.check_item(refs, dict(ok, answer="x"), LIB)
    assert any("must not have an answer" in e for e in errs)


@pytest.mark.parametrize("text,roles,want", [
    ("He said it. Later he agreed.", ["PM"], "They said it. Later they agreed."),
    ("She was sure, his plan is ready.", [], "They were sure, their plan is ready."),
    ("They asked him about himself.", [], "They asked them about themselves."),
    ("Later he personally thinks so.", [], "Later they personally think so."),
])
def test_neutralise_pronouns(text, roles, want):
    assert BT.neutralise_pronouns(text, roles) == want
