from audioqa.align import Turn, align, assign_speakers, relabel_speakers, repair_sentences, settle_overlaps
from audioqa.transcript import Word, build_segments


def W(text, start, end):
    return Word(text, start, end)


def speakers(words):
    return [w.speaker for w in words]


def test_word_takes_speaker_with_most_overlap():
    turns = [Turn("A", 0.0, 1.0), Turn("B", 1.0, 2.0)]
    words = [W("one", 0.1, 0.5), W("two", 0.9, 1.4), W("three", 1.5, 1.9)]
    assert speakers(assign_speakers(words, turns)) == ["A", "B", "B"]  # "two": 0.1 s in A, 0.4 s in B


def test_overlap_rule_exact():
    turns = [Turn("A", 0.0, 1.0), Turn("B", 1.0, 2.0)]
    assert speakers(assign_speakers([W("x", 0.8, 1.1)], turns)) == ["A"]  # 0.2 in A, 0.1 in B
    assert speakers(assign_speakers([W("x", 0.9, 1.3)], turns)) == ["B"]  # 0.1 in A, 0.3 in B


def test_overlapped_speech_uses_total_overlap_per_speaker():
    # A speaks twice inside the word (two turns), B once, longer than each of A's turns but shorter than their sum.
    turns = [Turn("A", 0.0, 0.3), Turn("A", 0.4, 0.7), Turn("B", 0.2, 0.55)]
    assert speakers(assign_speakers([W("x", 0.0, 0.7)], turns)) == ["A"]


def test_long_early_turn_still_found():
    # A long first turn must not be skipped because a short turn starts later.
    turns = [Turn("A", 0.0, 100.0), Turn("B", 10.0, 11.0), Turn("C", 20.0, 21.0)]
    assert speakers(assign_speakers([W("x", 50.0, 50.5)], turns)) == ["A"]


def test_word_in_gap_takes_nearest_turn_within_limit():
    turns = [Turn("A", 0.0, 1.0), Turn("B", 3.0, 4.0)]
    out = assign_speakers([W("x", 1.1, 1.3), W("y", 2.6, 2.8)], turns, max_gap=1.0)
    assert speakers(out) == ["A", "B"]


def test_word_far_from_any_turn_copies_previous_speaker():
    turns = [Turn("A", 0.0, 1.0), Turn("B", 50.0, 51.0)]
    out = assign_speakers([W("x", 0.2, 0.4), W("y", 20.0, 20.3), W("z", 50.1, 50.3)], turns, max_gap=1.0)
    assert speakers(out) == ["A", "A", "B"]


def test_far_first_word_takes_next_label():
    turns = [Turn("B", 50.0, 51.0)]
    assert speakers(assign_speakers([W("x", 0.0, 0.3), W("y", 50.1, 50.3)], turns)) == ["B", "B"]


def test_no_turns_uses_default_speaker():
    assert speakers(assign_speakers([W("x", 0.0, 0.3)], [])) == ["SPEAKER_00"]


def test_zero_length_word_inside_turn():
    assert speakers(assign_speakers([W("x", 0.5, 0.5)], [Turn("A", 0.0, 1.0)])) == ["A"]


def test_input_words_are_not_changed():
    words = [W("x", 0.0, 0.3)]
    assign_speakers(words, [Turn("A", 0.0, 1.0)])
    assert words[0].speaker is None


def test_relabel_in_order_of_first_word():
    words = [Word("a", 0, 1, "S9"), Word("b", 1, 2, "S2"), Word("c", 2, 3, "S9")]
    assert speakers(relabel_speakers(words)) == ["SPEAKER_00", "SPEAKER_01", "SPEAKER_00"]


def test_segments_break_on_speaker_change_pause_and_cap():
    rid = "0123456789abcdef"
    words = [Word("hi", 0, 0.2, "A"), Word("there.", 0.3, 0.6, "A"),
             Word("yes", 0.7, 0.9, "B"),
             Word("later", 5.0, 5.3, "B")]  # pause > 1.2 s
    segs = build_segments(words, rid)
    assert [(s.speaker, s.text) for s in segs] == [("A", "hi there."), ("B", "yes"), ("B", "later")]
    assert [s.id for s in segs] == [f"{rid}-00000", f"{rid}-00001", f"{rid}-00002"]
    capped = build_segments([Word(f"w{i}", i * 0.1, i * 0.1 + 0.05, "A") for i in range(130)], rid, max_words=60)
    assert [len(s.words) for s in capped] == [60, 60, 10]


def test_segment_breaks_after_sentence_end_only_when_long_enough():
    rid = "0123456789abcdef"
    short = [Word("a.", 0, 0.1, "A"), Word("b", 0.2, 0.3, "A")]
    assert len(build_segments(short, rid)) == 1
    long = [Word(f"w{i}", i * 0.1, i * 0.1 + 0.05, "A") for i in range(12)]
    long[-1].text = "end."
    long.append(Word("next", 1.3, 1.4, "A"))
    assert len(build_segments(long, rid)) == 2


def test_align_end_to_end_every_word_has_speaker_and_time():
    rid = "0123456789abcdef"
    words = [Word("hello", 0.0, 0.4), Word("there", 0.5, 0.9), Word("hi", 1.2, 1.4)]
    turns = [Turn("S3", 0.0, 1.0), Turn("S1", 1.1, 2.0)]
    segs = align(words, turns, rid)
    assert [(s.speaker, s.text, s.start, s.end) for s in segs] == [
        ("SPEAKER_00", "hello there", 0.0, 0.9), ("SPEAKER_01", "hi", 1.2, 1.4)]
    assert all(w.speaker and w.end >= w.start for s in segs for w in s.words)


def spoken(text, labels, step=0.3):
    return [Word(w, i * step, i * step + 0.2, s) for i, (w, s) in enumerate(zip(text.split(), labels, strict=True))]


def test_late_border_goes_back_to_the_speaker_of_the_sentence():
    words = spoken("shrink down the size of the control. Can I ask something?", "AAAAAAB" + "BBBB")
    assert speakers(repair_sentences(words)) == list("AAAAAAA" + "BBBB")


def test_early_border_and_stray_word_inside_a_sentence():
    assert speakers(repair_sentences(spoken("Is that appropriate for you?", "ABBBB"))) == list("BBBBB")
    assert speakers(repair_sentences(spoken("we wanted the smallest battery.", "AABAA"))) == list("AAAAA")


def test_sentence_without_a_clear_main_speaker_does_not_change():
    words = spoken("I think we no we should not.", "AAABBBB")
    assert speakers(repair_sentences(words)) == list("AAABBBB")


def test_short_reply_and_long_pause_keep_their_speaker():
    assert speakers(repair_sentences(spoken("Do you agree? Yes. Then we go on.", "AAABAAAA"))) == list("AAABAAAA")
    words = [Word("so", 0, 0.2, "B")] + [Word(w, 5 + i, 5.5 + i, "A") for i, w in enumerate("this is another one.".split())]
    assert speakers(repair_sentences(words))[0] == "B"


def test_repair_keeps_every_word_and_time():
    words = spoken("one two three four. five six", "AAABAB")
    out = repair_sentences(words)
    assert [(w.text, w.start, w.end) for w in out] == [(w.text, w.start, w.end) for w in words]


def test_nearest_turn_is_found_behind_many_short_turns():
    turns = [Turn("A", 0.0, 100.0)] + [Turn("B", 10.0 + i, 10.5 + i) for i in range(60)] + [Turn("C", 200.0, 201.0)]
    out = assign_speakers([W("x", 69.1, 69.3), W("y", 100.2, 100.4)], turns)
    assert speakers(out) == ["B", "A"]


def settled(words, turns):
    return speakers(settle_overlaps(assign_speakers(words, turns), turns))


def test_word_inside_two_turns_goes_to_the_speaker_of_the_sentence():
    words = spoken("we should do that in a similar way.", [None] * 8)
    turns = [Turn("A", 0.0, 2.4), Turn("B", 1.15, 1.75)]  # B talks during the whole of "in" and "a"
    assert speakers(assign_speakers(words, turns)) == list("AAAABBAA")
    assert settled(words, turns) == list("AAAAAAAA")


def test_short_reply_inside_a_long_turn_stays_with_the_person_who_replies():
    words = spoken("we should do that. Yeah. in a similar way.", [None] * 9)
    turns = [Turn("A", 0.0, 3.0), Turn("B", 1.15, 1.45)]
    assert settled(words, turns) == list("AAAABAAAA")


def test_word_that_one_speaker_covers_longer_does_not_change():
    words = spoken("we should do that.", [None] * 4)
    turns = [Turn("A", 0.0, 0.4), Turn("A", 0.6, 1.2), Turn("B", 0.3, 0.5)]
    assert settled(words, turns) == ["A", "B", "A", "A"]


def test_equal_sentence_keeps_the_first_choice():
    words = spoken("one two three.", [None] * 3)
    turns = [Turn("A", 0.0, 0.55), Turn("B", 0.29, 0.9)]
    before = speakers(assign_speakers(words, turns))
    assert before == ["A", "B", "B"] and settled(words, turns) == before


def test_align_uses_the_sentence_for_overlapped_words():
    words = spoken("I want to add three more things to it in the future.", [None] * 12)
    turns = [Turn("S1", 0.0, 3.6), Turn("S2", 0.88, 2.35)]
    assert [(s.speaker, len(s.words)) for s in align(words, turns, "r")] == [("SPEAKER_00", 12)]
