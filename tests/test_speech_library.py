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

SR = 16000


def speechlike(seconds, seed=0):
    rng = np.random.default_rng(seed)
    level = np.repeat(rng.random(int(seconds * 10) + 1), SR // 10)[: int(seconds * SR)]
    return (rng.standard_normal(len(level)) * level * 0.1).astype(np.float32)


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
