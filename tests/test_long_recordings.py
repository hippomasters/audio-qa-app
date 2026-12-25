"""Long files, a full GPU and progress in the speech stage, with fake models (no torch needed)."""
from types import SimpleNamespace

import numpy as np
import pytest
from conftest import needs_ffmpeg, write_tone_wav

from audioqa import Transcriber, Turn, Word
from audioqa import asr as asr_module
from audioqa import diarize as diarize_module
from audioqa.asr import CohereASR
from audioqa.diarize import NemotronDiarizer
from audioqa.gpu import SmallestStepFull

SR = 16000
CHUNK = 10  # s


class FakeProcessor:
    """Cuts the audio into chunks of 10 s and gives one row for each. The rows hold the first sample of the chunk."""

    def __init__(self):
        self.lengths = []

    def apply_transcription_request(self, audio, language, transcript_mode):
        self.lengths.append(len(audio))
        chunks = [audio[i: i + CHUNK * SR] for i in range(0, len(audio), CHUNK * SR)]
        mask = np.zeros((len(chunks), CHUNK * 100), dtype=np.int64)
        for row, chunk in enumerate(chunks):
            mask[row, : len(chunk) // 160] = 1
        return {"input_features": np.array([c[0] for c in chunks]), "attention_mask": mask, "audio_chunk_index": []}


def numbered(chunks, silent=()):
    """Audio whose samples hold the number of their chunk, so that a decoded word names the sound it comes from."""
    return np.concatenate([np.full(CHUNK * SR, 0 if i in silent else (i + 1) / 1000, dtype=np.float32) for i in range(chunks)])


def speech_model(monkeypatch, fits=99, batch=8):
    model = CohereASR(SimpleNamespace(asr_batch_size=batch))
    model.model, model.processor, model.calls = object(), FakeProcessor(), []

    def decode(inputs, rows):
        model.calls.append(len(rows))
        if len(rows) > fits:
            raise RuntimeError("CUDA out of memory. Tried to allocate 1 GiB")
        return [{"chunks": [{"text": f"w{round(float(inputs['input_features'][r]) * 1000)}", "timestamp": (1.0, 1.5)}], "unaligned_words": []}
                for r in rows]

    monkeypatch.setattr(model, "_decode", decode)
    return model


def test_long_file_goes_through_in_blocks_with_the_same_words(monkeypatch):
    audio = numbered(23)[: -3 * SR]
    whole = speech_model(monkeypatch).transcribe(audio)
    assert [(w.text, w.start) for w in whole] == [(f"w{i + 1}", i * CHUNK + 1.0) for i in range(23)]
    monkeypatch.setattr(asr_module, "BLOCK_S", 45)
    model, fractions = speech_model(monkeypatch), []
    assert model.transcribe(audio, fractions.append) == whole
    assert max(model.processor.lengths) <= 45 * SR and len(model.processor.lengths) > 4
    assert fractions == sorted(fractions) and fractions[-1] == 1.0 and fractions[0] < 0.25


def test_file_up_to_one_hour_is_one_block_with_the_batches_of_the_setting(monkeypatch):
    model = speech_model(monkeypatch)
    model.transcribe(numbered(20))
    assert model.processor.lengths == [200 * SR] and model.calls == [8, 8, 4]


def test_full_gpu_repeats_only_the_batch_that_failed(monkeypatch):
    expected = speech_model(monkeypatch).transcribe(numbered(20))
    model = speech_model(monkeypatch, fits=3)
    assert model.transcribe(numbered(20)) == expected
    assert model.calls == [8, 4] + [2] * 10
    assert model.settings.asr_batch_size == 8


def test_full_gpu_with_one_chunk_and_other_errors_end_the_job(monkeypatch):
    with pytest.raises(SmallestStepFull, match="out of memory"):
        speech_model(monkeypatch, fits=0).transcribe(numbered(20))
    model = speech_model(monkeypatch)
    monkeypatch.setattr(model, "_decode", lambda *a: (_ for _ in ()).throw(RuntimeError("shape mismatch")))
    with pytest.raises(RuntimeError, match="shape"):
        model.transcribe(numbered(2))


def test_chunks_of_digital_silence_do_not_reach_the_model(monkeypatch):
    model = speech_model(monkeypatch)
    words = model.transcribe(numbered(6, silent=(1, 2, 5)))
    assert [w.text for w in words] == ["w1", "w4", "w5"] and [w.start for w in words] == [1.0, 31.0, 41.0]
    assert speech_model(monkeypatch).transcribe(numbered(3, silent=(0, 1, 2))) == []


def test_very_quiet_sound_reaches_the_model():
    quiet = np.zeros(SR, dtype=np.float32)
    quiet[500] = 3 / 32768
    assert asr_module.has_sound(quiet, 0, 1.0)
    quiet[500] = 1 / 32768
    assert not asr_module.has_sound(quiet, 0, 1.0)


def diarizer(monkeypatch, whole_error=None, step_error=None):
    d, calls = NemotronDiarizer(SimpleNamespace(nemotron_threshold=0.5)), []

    def run(name, error):
        def logits(audio, progress=None):
            calls.append(name)
            if error:
                raise RuntimeError(error)
            return name, None
        return logits

    monkeypatch.setattr(d, "logits", run("whole", whole_error))
    monkeypatch.setattr(d, "logits_in_steps", run("steps", step_error))
    monkeypatch.setattr(d, "turns_from_logits", lambda logits, mask: [Turn(logits, 0, 1)])
    return d, calls


def test_speakers_of_a_long_file_are_found_in_steps(monkeypatch):
    monkeypatch.setattr(diarize_module, "WHOLE_S", 2)
    d, calls = diarizer(monkeypatch)
    d.diarize(np.zeros(2 * SR))
    d.diarize(np.zeros(2 * SR + 1))
    assert calls == ["whole", "steps"]


def test_full_gpu_while_speakers_are_found_goes_on_in_steps(monkeypatch):
    d, calls = diarizer(monkeypatch, whole_error="CUDA out of memory")
    assert d.diarize(np.zeros(SR)) == [Turn("steps", 0, 1)] and calls == ["whole", "steps"]
    d, _ = diarizer(monkeypatch, whole_error="CUDA out of memory", step_error="CUDA out of memory")
    with pytest.raises(SmallestStepFull):
        d.diarize(np.zeros(SR))
    d, calls = diarizer(monkeypatch, whole_error="shape mismatch")
    with pytest.raises(RuntimeError, match="shape"):
        d.diarize(np.zeros(SR))
    assert calls == ["whole"]


@needs_ffmpeg
def test_speaker_stage_reports_its_progress(tmp_path, settings):
    class Model:
        name = "fake"
        reports_progress = True

        def load(self):
            pass

        unload = load

        def transcribe(self, audio, progress=None):
            return [Word("hello", 0.1, 0.4)]

        def diarize(self, audio, progress=None):
            progress(0.5)
            return [Turn("X", 0.0, 1.0)]

    events = []
    model = Model()
    Transcriber(asr=model, diarizer=model, settings=settings).transcribe(
        write_tone_wav(tmp_path / "a.wav", seconds=1.0), progress=lambda stage, f: events.append((stage, f)))
    assert [f for stage, f in events if stage == "diarize"] == [0.0, 0.5, 1.0]
