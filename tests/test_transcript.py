import json

from audioqa.asr import merge_unaligned
from audioqa.transcript import Segment, Transcript, Word, build_segments

RID = "0123456789abcdef"


def make() -> Transcript:
    words = [Word("Hello", 0.32, 0.8, "SPEAKER_00"), Word("there.", 0.9, 1.5, "SPEAKER_00"),
             Word("Hi, Aditya!", 3725.5, 3726.0, "SPEAKER_01")]
    return Transcript(RID, "talk.mp3", 3730.0, build_segments(words, RID),
                      models={"asr": "a", "diarization": "d"}, timings={"total": 1.0},
                      turns=[{"speaker": "S0", "start": 0.3, "end": 1.6}])


def test_json_round_trip_keeps_everything():
    t = make()
    back = Transcript.from_json(t.to_json())
    assert back == t
    assert json.loads(t.to_json())["segments"][0]["id"] == f"{RID}-00000"


def test_segment_ids_are_stable_for_the_same_input():
    assert [s.id for s in make().segments] == [s.id for s in make().segments] == [f"{RID}-00000", f"{RID}-00001"]


def test_srt_format():
    srt = make().to_srt()
    assert srt == (
        "1\n00:00:00,320 --> 00:00:01,500\nSPEAKER_00: Hello there.\n"
        "\n"
        "2\n01:02:05,500 --> 01:02:06,000\nSPEAKER_01: Hi, Aditya!\n"
    )


def test_txt_format_and_renamed_speakers():
    t = make()
    assert t.to_txt() == "[00:00:00.320] SPEAKER_00: Hello there.\n[01:02:05.500] SPEAKER_01: Hi, Aditya!\n"
    names = {"SPEAKER_01": "Aditya"}
    assert "Aditya: Hi, Aditya!" in t.to_txt(names)
    assert "Aditya: Hi, Aditya!" in t.to_srt(names)
    assert "SPEAKER_00: Hello there." in t.to_srt(names)


def test_srt_never_has_zero_length_cue():
    t = Transcript(RID, "x", 1.0, [Segment(f"{RID}-00000", "A", 1.0, 1.0, "hm", [Word("hm", 1.0, 1.0, "A")])])
    first, second = t.to_srt().splitlines()[1].split(" --> ")
    assert first != second


def test_speakers_and_words_properties():
    t = make()
    assert t.speakers == ["SPEAKER_00", "SPEAKER_01"]
    assert [w.text for w in t.words] == ["Hello", "there.", "Hi, Aditya!"]


def test_merge_unaligned_spreads_times_between_neighbours():
    chunks = [{"text": "a", "timestamp": (0.0, 1.0)}, {"text": "d", "timestamp": (4.0, 5.0)}]
    unaligned = [{"text": "b", "index": 1}, {"text": "c", "index": 2}]
    out = merge_unaligned(chunks, unaligned, chunk_end=6.0)
    assert [w[0] for w in out] == ["a", "b", "c", "d"]
    assert out[1][1:] == (1.0, 2.5) and out[2][1:] == (2.5, 4.0)


def test_merge_unaligned_at_the_end_uses_chunk_end():
    chunks = [{"text": "a", "timestamp": (0.0, 1.0)}]
    out = merge_unaligned(chunks, [{"text": "b", "index": 1}], chunk_end=3.0)
    assert out[1] == ("b", 1.0, 3.0)


def test_merge_unaligned_all_unaligned():
    out = merge_unaligned([], [{"text": "x", "index": 0}], chunk_end=2.0)
    assert out == [("x", 0.0, 2.0)]


def test_merge_unaligned_keeps_every_word_when_the_positions_are_wrong():
    chunks = [{"text": "a", "timestamp": (0.0, 1.0)}]
    for positions in ([2, 2], [0, 9], [-3, -3], [1, 1]):
        unaligned = [{"text": t, "index": i} for t, i in zip("bc", positions)]
        out = merge_unaligned(chunks, unaligned, chunk_end=3.0)
        assert sorted(w[0] for w in out) == ["a", "b", "c"]
        assert [w[0] for w in out if w[0] != "a"] == ["b", "c"]
        assert all(x[2] <= y[1] for x, y in zip(out, out[1:]))
