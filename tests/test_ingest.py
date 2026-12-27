import errno
import struct
import subprocess
import wave

import numpy as np
import pytest
from conftest import needs_ffmpeg, write_tone_wav

from audioqa import ingest as ing
from audioqa.ingest import IngestError, check_extension, content_hash, ingest, is_recording_id, read_wav, safe_filename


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
    ("my talk; rm -rf ~.mp3", "my talk; rm -rf ~.mp3"),
    ("what? a <b> c:d|e*.mp3", "what_ a _b_ c_d_e_.mp3"),
    ("बैठक.wav", "बैठक.wav"),
    ("मीटिंग.wav", "मीटिंग.wav"),
    ("Q3 résumé (final).wav", "Q3 résumé (final).wav"),
    ("re\u0301sume\u0301.wav", "résumé.wav"),
    ("会议 記録.m4a", "会议 記録.m4a"),
    ("safe\u202e3pm.exe.mp3", "safe3pm.exe.mp3"),
    ("क्\u200dष.wav", "क्\u200dष.wav"),
    ("\u200d\u200c", "upload"),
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
    assert len(safe_filename("a." + "x" * 500)) <= 120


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


@pytest.mark.parametrize("channels", [1, 2])
def test_read_wav_in_parts_gives_every_sample(tmp_path, channels):
    frames = np.random.default_rng(0).integers(-32768, 32767, (150 * 100 + 7) * channels, dtype=np.int16)
    path = tmp_path / "a.wav"
    with wave.open(str(path), "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(2)
        w.setframerate(100)
        w.writeframes(frames.tobytes())
    audio, rate = read_wav(path)
    expected = (frames.astype(np.float32) / 32768.0).reshape(-1, channels).mean(axis=1)
    assert rate == 100 and audio.dtype == np.float32 and np.array_equal(audio, expected)


@needs_ffmpeg
def test_hostile_name_is_not_used_as_path_or_option(tmp_path, settings):
    src = write_tone_wav(tmp_path / "-i.wav", seconds=1.0)  # name looks like an FFmpeg option
    rec = ingest(src, settings, display_name="../../evil name;rm.wav")
    assert rec.name == "evil name;rm.wav"
    assert rec.wav_path.parent == settings.cache_dir / "wav"
    ok = ingest(src, settings)  # the real file name "-i.wav" is passed as an absolute path
    assert ok.id == rec.id


@needs_ffmpeg
def test_garbage_with_audio_extension_is_rejected_and_leaves_no_file(tmp_path, settings, caplog):
    bad = tmp_path / "fake.mp3"
    bad.write_bytes(b"this is not audio" * 100)
    with caplog.at_level("WARNING"), pytest.raises(IngestError, match="could not be read"):
        ingest(bad, settings)
    assert "Invalid data found" in caplog.text
    assert not list((settings.cache_dir / "wav").glob("*"))


@needs_ffmpeg
def test_duration_limit(tmp_path, settings):
    settings.max_duration_s = 2.0
    src = write_tone_wav(tmp_path / "long.wav", seconds=5.0, rate=16000, channels=1)
    with pytest.raises(IngestError, match="longer than"):
        ingest(src, settings)
    assert not list((settings.cache_dir / "wav").glob("*"))

# ---- incomplete and damaged files
def ffmpeg(*args):
    subprocess.run([ing.find_ffmpeg(), "-v", "error", "-y", *map(str, args)], check=True)


VIDEO = ["-f", "lavfi", "-i", "testsrc=duration=20:size=160x120:rate=10"]
SOUND = ["-f", "lavfi", "-i", "anoisesrc=duration=20:amplitude=0.2:sample_rate=44100:seed=1"]
FORMATS = {
    "wav": [], "flac": [], "mp3": [], "ogg": [], "opus": [], "m4a": ["-movflags", "+faststart"], "mkv": [], "webm": [], "wma": [],
    "video.mp4": ["-c:v", "mpeg4", "-movflags", "+faststart"], "avi": ["-c:v", "mpeg4"], "mpg": ["-r", "25"],
    "noheader.mp3": ["-q:a", "5", "-write_xing", "0"], "fragments.mp4": ["-movflags", "frag_keyframe+empty_moov"],
}


def make(folder, name):
    path = folder / f"a.{name}"
    ffmpeg(*(VIDEO if name in ("video.mp4", "avi", "mpg") else []), *SOUND, *FORMATS[name], path)
    return path


@pytest.fixture
def big(settings):
    settings.max_upload_mb = 50
    return settings


@needs_ffmpeg
@pytest.mark.parametrize("name", FORMATS)
def test_a_good_file_has_no_warning(tmp_path, big, name):
    rec = ingest(make(tmp_path, name), big)
    assert rec.warning is None and rec.duration_s == pytest.approx(20, abs=0.3)


@needs_ffmpeg
@pytest.mark.parametrize("name", [n for n in FORMATS if n not in ("mpg", "noheader.mp3")])  # these two have no length and no end mark
def test_half_a_file_is_read_with_a_warning(tmp_path, big, name):
    data = make(tmp_path, name).read_bytes()
    cut = tmp_path / f"cut.{name}"
    cut.write_bytes(data[: len(data) // 2 // 2 * 2])
    rec = ingest(cut, big)
    assert 5 < rec.duration_s < 15 and "incomplete or damaged" in rec.warning
    assert ingest(cut, big).warning == rec.warning  # also when the WAV is already there
    audio, rate = read_wav(rec.wav_path)
    assert len(audio) / rate == pytest.approx(rec.duration_s)  # the stored warning is not sound


@needs_ffmpeg
@pytest.mark.parametrize("name", ["flac", "mp3", "ogg", "m4a", "mkv", "video.mp4"])
def test_a_damaged_middle_gives_a_warning(tmp_path, big, name):
    data = bytearray(make(tmp_path, name).read_bytes())
    third = len(data) // 3
    data[third: 2 * third] = np.random.default_rng(3).bytes(third)
    bad = tmp_path / f"bad.{name}"
    bad.write_bytes(data)
    assert "incomplete or damaged" in ingest(bad, big).warning


@needs_ffmpeg
def test_harmless_oddities_give_no_warning(tmp_path, big):
    mp3 = make(tmp_path, "mp3").read_bytes()
    plain = make(tmp_path, "noheader.mp3").read_bytes()
    wav = bytearray(make(tmp_path, "wav").read_bytes())
    wav[4:8] = struct.pack("<I", 0xFFFFFFFF)  # a program that recorded to a pipe
    at = wav.index(b"data")
    wav[at + 4: at + 8] = struct.pack("<I", 0xFFFFFFFF)
    picture = np.random.default_rng(1).bytes(300_000)
    item = struct.pack("<II", len(picture), 2) + b"Cover Art (Front)\0" + picture
    size = struct.pack("<IIII", 2000, len(item) + 32, 1, 0x80000000) + bytes(8)
    files = {"cover.mp3": mp3 + item + b"APETAGEX" + size, "cover, no length.mp3": plain + item + b"APETAGEX" + size, "tag.mp3": mp3 + b"TAG" + b"x" * 125, "padding.mp3": mp3 + bytes(4096), "middle.mp3": plain[1000:], "pipe.wav": bytes(wav)}
    for name, data in files.items():
        (tmp_path / name).write_bytes(data)
        assert ingest(tmp_path / name, big).warning is None, name


@needs_ffmpeg
def test_a_video_that_is_longer_than_its_sound_gives_no_warning(tmp_path, big):
    path = tmp_path / "short sound.mp4"
    ffmpeg(*VIDEO, "-f", "lavfi", "-i", "sine=duration=6", "-c:v", "mpeg4", path)
    rec = ingest(path, big)
    assert rec.warning is None and rec.duration_s == pytest.approx(6, abs=0.3)


@needs_ffmpeg
def test_a_full_disk_is_not_a_damaged_file(tmp_path, settings, monkeypatch):
    real = ing._run_ffmpeg

    def full(args, timeout):
        code, messages = real(args, timeout)
        return (228, "av_interleaved_write_frame(): No space left on device") if "-y" in args else (code, messages)

    monkeypatch.setattr(ing, "_run_ffmpeg", full)
    with pytest.raises(OSError) as error:
        ingest(write_tone_wav(tmp_path / "a.wav", 1.0, 16000, 1), settings)
    assert error.value.errno == errno.ENOSPC and not list((settings.cache_dir / "wav").iterdir())


# ---- several audio tracks
def strength(rec, hz):
    audio, rate = read_wav(rec.wav_path)
    spectrum = np.abs(np.fft.rfft(audio))
    f = np.fft.rfftfreq(len(audio), 1 / rate)
    return spectrum[(f > hz - 20) & (f < hz + 20)].max()


@needs_ffmpeg
def test_all_tracks_are_mixed_and_keep_their_start(tmp_path, big):
    path = tmp_path / "screen.mkv"
    ffmpeg("-f", "lavfi", "-i", "sine=frequency=300:duration=10", "-itsoffset", "4", "-f", "lavfi", "-i", "sine=frequency=2000:duration=10",
           "-map", "0:a", "-map", "1:a", path)
    rec = ingest(path, big)
    assert rec.duration_s == pytest.approx(14, abs=0.2) and rec.warning is None
    assert 0.5 < strength(rec, 2000) / strength(rec, 300) < 2
    audio, rate = read_wav(rec.wav_path)
    early = np.abs(np.fft.rfft(audio[: 3 * rate]))
    assert early[3 * 2000] < 0.02 * early[3 * 300]  # the second track is silent before its start


@needs_ffmpeg
def test_loud_tracks_do_not_clip(tmp_path, big):
    path = tmp_path / "loud.mkv"
    loud = ["-f", "lavfi", "-i", "aevalsrc=0.9*sin(2*PI*440*t):d=5"]
    ffmpeg(*loud, *loud, "-map", "0:a", "-map", "1:a", path)
    audio, _ = read_wav(ingest(path, big).wav_path)
    assert 0.5 < np.abs(audio).max() < 0.99


@needs_ffmpeg
def test_a_track_that_cannot_be_mixed_leaves_the_other_one_with_a_warning(tmp_path, big, monkeypatch):
    path = tmp_path / "two.mkv"
    ffmpeg("-f", "lavfi", "-i", "sine=duration=3", "-f", "lavfi", "-i", "sine=duration=3", "-map", "0:a", "-map", "1:a", path)
    monkeypatch.setattr(ing, "probe", lambda src: ing.Probe([0, 7], 3.0))  # track 7 does not exist
    rec = ingest(path, big)
    assert rec.duration_s == pytest.approx(3, abs=0.1) and "Only one of the 2 audio tracks" in rec.warning


@needs_ffmpeg
def test_file_names_that_the_system_cannot_print_do_not_stop_the_import(tmp_path, big):
    source = tmp_path / "बैठक é.wav"
    write_tone_wav(source, 1.0, 16000, 1)
    assert ingest(source, big).name == "बैठक é.wav"


def write_channels(path, *channels, rate=16000):
    """A WAV file without channel names; each argument is the loudness of a 440 Hz tone in one channel."""
    tone = np.sin(2 * np.pi * 440 * np.arange(2 * rate) / rate)
    data = (np.stack([c * tone for c in channels], axis=1) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(len(channels))
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(data.tobytes())
    return path


def loudest(path):
    return float(np.abs(read_wav(path)[0]).max())


@needs_ffmpeg
@pytest.mark.parametrize("count", [3, 4, 5, 6, 8])
def test_every_microphone_of_a_multichannel_file_is_heard(tmp_path, count):
    for i in range(count):
        src = write_channels(tmp_path / f"{i}.wav", *[0.8 if k == i else 0 for k in range(count)])
        ing.decode_to_wav(src, tmp_path / "out.wav")
        assert loudest(tmp_path / "out.wav") == pytest.approx(0.8 / count, rel=0.05)


@needs_ffmpeg
def test_microphones_are_heard_in_a_file_with_several_tracks(tmp_path):
    src = write_channels(tmp_path / "in.wav", 0, 0, 0.6)
    two = tmp_path / "two.mkv"
    subprocess.run([ing.find_ffmpeg(), "-v", "error", "-i", src, "-i", src, "-map", "0:a", "-map", "1:a", "-c", "copy", two], check=True)
    ing.decode_to_wav(two, tmp_path / "out.wav")
    assert loudest(tmp_path / "out.wav") > 0.3


@needs_ffmpeg
def test_opposite_stereo_channels_do_not_become_silence(tmp_path):
    ing.decode_to_wav(write_channels(tmp_path / "in.wav", 0.5, -0.5), tmp_path / "out.wav")
    assert loudest(tmp_path / "out.wav") == pytest.approx(0.5, rel=0.05)
    named = tmp_path / "in.flac"
    subprocess.run([ing.find_ffmpeg(), "-v", "error", "-i", tmp_path / "in.wav", named], check=True)
    ing.decode_to_wav(named, tmp_path / "out.wav")
    assert loudest(tmp_path / "out.wav") == pytest.approx(0.5, rel=0.05)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["in.flac", "in.wav", "out.wav"]


@needs_ffmpeg
@pytest.mark.parametrize("right, heard", [(-0.4, 0.4), (0.4, 0.4 * 2**0.5), (0, 0.2 * 2**0.5)])
def test_opposite_channels_are_heard_in_a_file_with_several_tracks(tmp_path, right, heard):
    other, both = write_channels(tmp_path / "other.wav", 0.1), tmp_path / "both.mkv"
    stereo = write_channels(tmp_path / "stereo.wav", 0.4, right)
    subprocess.run([ing.find_ffmpeg(), "-v", "error", "-i", other, "-i", stereo, "-map", "0", "-map", "1", "-c:a", "flac", both], check=True)
    _, warning = ing.decode_to_wav(both, tmp_path / "out.wav")
    assert warning is None and loudest(tmp_path / "out.wav") == pytest.approx(heard + 0.1, rel=0.05)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["both.mkv", "other.wav", "out.wav", "stereo.wav"]


@needs_ffmpeg
def test_two_opposite_tracks_and_a_late_start_are_kept(tmp_path):
    a, b = write_channels(tmp_path / "a.wav", 0.3, -0.3), write_channels(tmp_path / "b.wav", 0.2, -0.2)
    both = tmp_path / "both.mkv"
    subprocess.run([ing.find_ffmpeg(), "-v", "error", "-i", a, "-itsoffset", "3", "-i", b, "-map", "0", "-map", "1", "-c:a", "flac", both], check=True)
    duration, warning = ing.decode_to_wav(both, tmp_path / "out.wav")
    audio, rate = read_wav(tmp_path / "out.wav")
    assert warning is None and duration == pytest.approx(5, abs=0.1)
    assert np.abs(audio[: 2 * rate]).max() == pytest.approx(0.3, rel=0.05)
    assert np.abs(audio[int(3.2 * rate):]).max() == pytest.approx(0.2, rel=0.05)


@needs_ffmpeg
@pytest.mark.parametrize("left, right, mix", [(0.5, 0.5, 0.5), (0, 0.5, 0.25), (0.5, 0, 0.25), (0, 0, 0), (0.002, 0.002, 0.002)])
def test_normal_quiet_and_one_sided_stereo_keep_the_mean_of_both_channels(tmp_path, left, right, mix):
    ing.decode_to_wav(write_channels(tmp_path / "in.wav", left, right), tmp_path / "out.wav")
    assert loudest(tmp_path / "out.wav") == pytest.approx(mix, abs=0.01 * mix + 2 / 32768)
