import wave

import pytest
from conftest import needs_ffmpeg, write_tone_wav

from audioqa import ingest as ing
from audioqa.ingest import IngestError, check_extension, content_hash, ingest, is_recording_id, safe_filename


@pytest.mark.parametrize("raw, expected", [
    ("../../etc/passwd", "passwd"),
    ("..\\..\\windows\\system32\\evil.mp3", "evil.mp3"),
    ("/abs/path/talk.wav", "talk.wav"),
    ("-i", "-i"),
    ("..", "upload"),
    (".", "upload"),
    ("", "upload"),
    (None, "upload"),
    (".hidden.mp3", "hidden.mp3"),
    ("a\x00b\nc.mp3", "abc.mp3"),
    ("my talk; rm -rf ~.mp3", "my talk_ rm -rf _.mp3"),
    ("a..b...c.mp3", "a.b.c.mp3"),
])
def test_safe_filename(raw, expected):
    assert safe_filename(raw) == expected


def test_safe_filename_never_has_separator_or_is_empty():
    for raw in ["a/b", "a\\b", "....//", "\u202e\u0000", "é/ü.mp3", " "]:
        out = safe_filename(raw)
        assert out and "/" not in out and "\\" not in out and out not in {".", ".."}


def test_safe_filename_length_keeps_extension():
    out = safe_filename("x" * 500 + ".mp3", max_len=50)
    assert len(out) == 50 and out.endswith(".mp3")


def test_extension_check():
    assert check_extension("a.MP3") == ".mp3"
    assert check_extension("clip.mkv") == ".mkv"
    for bad in ["a.exe", "a", "a.txt", "a.mp3.exe"]:
        with pytest.raises(IngestError):
            check_extension(bad)


def test_recording_id_format(tmp_path):
    f = tmp_path / "a.wav"
    f.write_bytes(b"hello")
    rid = content_hash(f)
    assert is_recording_id(rid) and len(rid) == 16
    for bad in ["", "../x", "ABCDEF0123456789", "0123456789abcde", "0123456789abcdeg", None]:
        assert not is_recording_id(bad)


def test_hash_depends_on_content_not_name(tmp_path):
    a, b, c = tmp_path / "a.wav", tmp_path / "b.mp3", tmp_path / "c.wav"
    a.write_bytes(b"same")
    b.write_bytes(b"same")
    c.write_bytes(b"other")
    assert content_hash(a) == content_hash(b) != content_hash(c)


def test_rejects_missing_empty_and_wrong_type(tmp_path, settings):
    with pytest.raises(IngestError, match="not a file"):
        ingest(tmp_path / "nope.wav", settings)
    empty = tmp_path / "e.wav"
    empty.write_bytes(b"")
    with pytest.raises(IngestError, match="empty"):
        ingest(empty, settings)
    exe = tmp_path / "x.exe"
    exe.write_bytes(b"MZ")
    with pytest.raises(IngestError, match="unsupported"):
        ingest(exe, settings)


def test_rejects_file_over_size_limit(tmp_path, settings):
    big = tmp_path / "big.wav"
    big.write_bytes(b"\0" * (settings.max_upload_bytes + 1))
    with pytest.raises(IngestError, match="larger than"):
        ingest(big, settings)


def test_ffmpeg_missing_gives_clear_error(tmp_path, settings, monkeypatch):
    monkeypatch.setenv("AUDIOQA_FFMPEG", "")
    monkeypatch.setattr(ing.shutil, "which", lambda name: None)
    f = write_tone_wav(tmp_path / "t.wav", 0.5)
    with pytest.raises(IngestError, match="ffmpeg not found"):
        ingest(f, settings)


@needs_ffmpeg
def test_converts_to_16k_mono_and_caches(tmp_path, settings):
    src = write_tone_wav(tmp_path / "tone.wav", seconds=1.5, rate=44100, channels=2)
    rec = ingest(src, settings)
    assert is_recording_id(rec.id) and rec.wav_path.name == f"{rec.id}.wav"
    assert rec.wav_path.parent == settings.cache_dir / "wav"
    with wave.open(str(rec.wav_path)) as w:
        assert (w.getframerate(), w.getnchannels(), w.getsampwidth()) == (16000, 1, 2)
    assert rec.duration_s == pytest.approx(1.5, abs=0.05)
    mtime = rec.wav_path.stat().st_mtime_ns
    again = ingest(src, settings)
    assert again.id == rec.id and again.wav_path.stat().st_mtime_ns == mtime  # cache hit, no re-decode
    assert not list((settings.cache_dir / "wav").glob("*.part"))


@needs_ffmpeg
def test_hostile_name_is_not_used_as_path_or_option(tmp_path, settings):
    src = write_tone_wav(tmp_path / "-i.wav", seconds=1.0)  # name looks like an FFmpeg option
    rec = ingest(src, settings, display_name="../../evil name;rm.wav")
    assert rec.name == "evil name_rm.wav"
    assert rec.wav_path.parent == settings.cache_dir / "wav"
    ok = ingest(src, settings)  # the real file name "-i.wav" is passed as an absolute path
    assert ok.id == rec.id


@needs_ffmpeg
def test_garbage_with_audio_extension_is_rejected_and_leaves_no_file(tmp_path, settings):
    bad = tmp_path / "fake.mp3"
    bad.write_bytes(b"this is not audio" * 100)
    with pytest.raises(IngestError, match="could not decode"):
        ingest(bad, settings)
    assert not list((settings.cache_dir / "wav").glob("*"))


@needs_ffmpeg
def test_duration_limit(tmp_path, settings):
    settings.max_duration_s = 2.0
    src = write_tone_wav(tmp_path / "long.wav", seconds=5.0, rate=16000, channels=1)
    with pytest.raises(IngestError, match="longer than"):
        ingest(src, settings)
    assert not list((settings.cache_dir / "wav").glob("*"))
