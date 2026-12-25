"""The speech wrappers with the real processors of transformers and small models with random weights (no download, CPU).

Needs torch and transformers; without them the file is skipped. The random models say nothing about quality. They show
that the work in parts gives the same numbers as one pass over the whole file.
"""
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from audioqa import asr as asr_module  # noqa: E402
from audioqa.asr import CohereASR  # noqa: E402
from audioqa.diarize import NemotronDiarizer  # noqa: E402

SR = 16000


def speechlike(seconds, seed=0):
    rng = np.random.default_rng(seed)
    level = np.repeat(rng.random(int(seconds * 10) + 1), SR // 10)[: int(seconds * SR)]
    return (rng.standard_normal(len(level)) * level * 0.1).astype(np.float32)


@pytest.fixture(scope="module")
def diarizer():
    from transformers import Nemotron3DiarizationConfig, Nemotron3DiarizationForAudioFrameClassification, Nemotron3DiarizationProcessor
    from transformers.models.nemotron_asr_streaming.feature_extraction_nemotron_asr_streaming import NemotronAsrStreamingFeatureExtractor

    torch.manual_seed(0)
    d = NemotronDiarizer()
    config = Nemotron3DiarizationConfig(
        audio_config={"hidden_size": 32, "intermediate_size": 64, "num_hidden_layers": 2, "num_attention_heads": 2},
        head_config={"hidden_size": 16, "audio_hidden_size": 32})
    d.model = Nemotron3DiarizationForAudioFrameClassification(config).eval()
    with torch.no_grad():  # larger weights: each frame then depends clearly on the context and on the speaker cache
        for p in d.model.model.parameters():
            p.mul_(6 if p.dim() > 1 else 1)
        for p in d.model.classifier.parameters():
            p.mul_(8)
    d.processor = Nemotron3DiarizationProcessor(NemotronAsrStreamingFeatureExtractor(feature_size=128))
    return d


@pytest.mark.parametrize("left", [0, 25])
@pytest.mark.parametrize("seconds", [3.017, 27.2, 27.203, 29.0, 100.005, 190.4])
def test_steps_give_the_logits_of_the_whole_file(diarizer, seconds, left):
    diarizer.model.config.chunk_left_context = left
    audio = speechlike(seconds)
    whole, whole_mask = diarizer.logits(audio)
    fractions = []
    steps, steps_mask = diarizer.logits_in_steps(audio, fractions.append)
    assert steps.shape == whole.shape
    assert torch.equal(steps_mask.bool(), whole_mask.bool())
    valid = whole_mask[0].bool()
    assert whole[0][valid].std() > 0.1
    torch.testing.assert_close(steps[0][valid], whole[0][valid], atol=1e-5, rtol=1e-5)
    assert fractions == sorted(fractions) and fractions[-1] == 1.0
    assert diarizer.turns_from_logits(steps, steps_mask) == diarizer.turns_from_logits(whole, whole_mask)


class Requests:
    """The part of the Cohere processor that needs no tokenizer: the real feature extractor."""

    def __init__(self):
        from transformers.models.cohere_asr.feature_extraction_cohere_asr import CohereAsrFeatureExtractor

        self.extractor = CohereAsrFeatureExtractor()

    def apply_transcription_request(self, audio, language, transcript_mode):
        return self.extractor(audio, sampling_rate=SR, return_tensors="pt")


def test_blocks_have_the_chunks_and_features_of_the_whole_file(monkeypatch):
    audio = speechlike(400.123)
    model = CohereASR(SimpleNamespace(asr_batch_size=8))
    model.processor = Requests()

    def rows():
        return [(round(o, 2), round(d, 2), batch["input_features"][i][: round(d * 100)])
                for batch, offsets, durations in model._blocks(audio) for i, (o, d) in enumerate(zip(offsets, durations))]

    whole = rows()
    monkeypatch.setattr(asr_module, "BLOCK_S", 90)
    blocks = rows()
    assert len(whole) > 10 and [r[:2] for r in blocks] == [r[:2] for r in whole]
    for a, b in zip(blocks, whole):
        torch.testing.assert_close(a[2], b[2], atol=1e-4, rtol=1e-4)
    assert whole[-1][0] + whole[-1][1] == pytest.approx(400.12, abs=0.011)
