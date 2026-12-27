"""Transcriber with fake models (CPU only): stage order, progress, timings, output."""
import numpy as np
import pytest
from conftest import needs_ffmpeg, write_tone_wav

from audioqa import IngestError, Transcriber, Turn, Word


class FakeASR:
    name = "fake-asr"

    def __init__(self):
        self.loaded = False
        self.audio_len = None

    def load(self):
        self.loaded = True

    def unload(self):
        self.loaded = False

    def transcribe(self, audio, progress=None):
        assert isinstance(audio, np.ndarray) and audio.dtype == np.float32
        self.audio_len = len(audio)
        for f in (0.5, 1.0):
            if progress:
                progress(f)
        return [Word("hello", 0.1, 0.4), Word("world", 0.5, 0.8), Word("bye", 1.5, 1.8)]


class FakeDiarizer:
    name = "fake-diar"

    def load(self):
        pass

    def unload(self):
        pass

    def diarize(self, audio, progress=None):
        return [Turn("X", 0.0, 1.0), Turn("Y", 1.2, 2.0)]


@needs_ffmpeg
def test_transcribe_runs_stages_in_order_with_progress_and_timings(tmp_path, settings):
    src = write_tone_wav(tmp_path / "a.wav", seconds=2.0)
    events = []
    t = Transcriber(asr=FakeASR(), diarizer=FakeDiarizer(), settings=settings)
    load = t.load()
    assert set(load) == {"asr", "diarize"}
    tr = t.transcribe(src, progress=lambda s, f: events.append((s, f)))

    stages = [s for s, _ in events]
    assert [s for i, s in enumerate(stages) if i == 0 or s != stages[i - 1]] == ["ingest", "asr", "diarize", "align"]
    assert events[0] == ("ingest", 0.0) and events[-1] == ("align", 1.0)
    for stage in ("ingest", "asr", "diarize", "align"):
        assert (stage, 1.0) in events
    assert all(0.0 <= f <= 1.0 for _, f in events)

    assert {"ingest", "asr", "diarize", "align", "total", "audio_s", "rtf"} <= set(tr.timings)
    assert tr.timings["total"] >= sum(tr.timings[k] for k in ("ingest", "asr", "diarize", "align")) - 1e-6
    assert tr.models == {"asr": "fake-asr", "diarization": "fake-diar"}
    assert [(s.speaker, s.text) for s in tr.segments] == [("SPEAKER_00", "hello world"), ("SPEAKER_01", "bye")]
    assert tr.duration_s == pytest.approx(2.0, abs=0.05)
    assert tr.turns[0] == {"speaker": "X", "start": 0.0, "end": 1.0}
    assert tr.segments[0].id.startswith(tr.recording_id)


@needs_ffmpeg
def test_ingest_error_stops_before_models_run(tmp_path, settings):
    asr = FakeASR()
    bad = tmp_path / "x.mp3"
    bad.write_bytes(b"not audio")
    with pytest.raises(IngestError):
        Transcriber(asr=asr, diarizer=FakeDiarizer(), settings=settings).transcribe(bad)
    assert asr.audio_len is None


@needs_ffmpeg
def test_same_file_gives_same_ids(tmp_path, settings):
    src = write_tone_wav(tmp_path / "a.wav", seconds=2.0)
    t = Transcriber(asr=FakeASR(), diarizer=FakeDiarizer(), settings=settings)
    a, b = t.transcribe(src), t.transcribe(src)
    assert a.recording_id == b.recording_id
    assert [s.id for s in a.segments] == [s.id for s in b.segments]
