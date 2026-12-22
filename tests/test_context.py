from types import SimpleNamespace

import pytest

from audioqa.context import blocks_from_hits, estimate_tokens, fit_passages, make_blocks, readable_turns, render
from audioqa.retrieval import turn_window_chunks


def turn(speaker, text, start, end):
    return {"speaker": speaker, "text": text, "start": start, "end": end}


def solo_hits(minutes, max_words=500):
    """A talk with one speaker, 170 words a minute, as search results in time order."""
    segments = [{"id": f"r-{i}", "speaker": "SPEAKER_00", "start": i * 6.0, "end": i * 6.0 + 5.8,
                 "text": f"Point {i} has " + "some words " * 7 + "here."} for i in range(minutes * 10)]
    return [SimpleNamespace(chunk_id=c.id, recording_id="r", start=c.start, end=c.end, text=c.text, turns=c.turns)
            for c in turn_window_chunks(segments, "r", max_words, 2)]


def test_sixty_minutes_of_one_speaker_give_text_inside_the_budget():
    hits = solo_hits(60)
    text = render(fit_passages(hits, 6000))
    assert text and 4000 < estimate_tokens(text) <= 6000
    assert "Point 0 has" in text


def test_a_passage_over_the_budget_is_an_error_and_not_an_empty_context():
    whole = solo_hits(60, max_words=100_000)
    assert len(whole) == 1
    with pytest.raises(ValueError, match="index the recording again"):
        fit_passages(whole, 6000)


def test_overlapping_passages_do_not_repeat_text():
    hits = solo_hits(10)
    assert hits[1].start < hits[0].end
    text = render(blocks_from_hits(hits))
    assert all(text.count(f"Point {i} has") == 1 for i in range(100))


def test_blocks_name_the_speaker_and_use_the_name_of_the_user():
    turns = [turn("SPEAKER_00", "What is the price?", 0, 2), turn("SPEAKER_01", "Twenty five euros.", 2.1, 4)]
    assert make_blocks(turns, "r")[0].text == "Speaker 1: What is the price?\nSpeaker 2: Twenty five euros."
    assert "Asha: Twenty five" in make_blocks(turns, "r", names={"SPEAKER_01": "Asha"})[0].text


def test_listener_sounds_go_but_a_reply_to_a_question_stays():
    turns = [turn("A", "We start with the case.", 0, 2), turn("B", "Mm-hmm.", 2.1, 2.3), turn("A", "Do you agree?", 2.5, 3.5), turn("B", "Yeah.", 3.6, 3.9)]
    assert [t["text"] for t in readable_turns(turns)] == ["We start with the case. Do you agree?", "Yeah."]
