"""Stage 7: cross-encoder reranking (BAAI/bge-reranker-v2-m3) -> calibrated 0..1 scores.

The sigmoid of the cross-encoder logit is comparable across questions, so it can drive
the refusal threshold (unlike the raw L2 distance used by the old app).
"""

from __future__ import annotations

import math
import threading

from .device import torch_device


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x)) if x >= 0 else math.exp(x) / (1.0 + math.exp(x))


class CrossEncoderReranker:
    def __init__(self, model_name: str = "BAAI/bge-reranker-v2-m3", device: str | None = None):
        self.model_name = model_name
        self.device = device
        self._model = None
        self._lock = threading.Lock()

    def _load(self):
        with self._lock:
            if self._model is None:
                from sentence_transformers import CrossEncoder

                device = self.device or torch_device()
                kwargs = {"max_length": 512, "device": device}
                if device == "cuda":
                    import torch

                    kwargs["model_kwargs"] = {"torch_dtype": torch.float16}
                self._model = CrossEncoder(self.model_name, **kwargs)
        return self._model

    def score(self, query: str, texts: list[str]) -> list[float]:
        if not texts:
            return []
        model = self._load()
        import torch

        logits = model.predict(
            [(query, t) for t in texts], batch_size=16, activation_fn=torch.nn.Identity(),
            show_progress_bar=False,
        )
        return [_sigmoid(float(x)) for x in logits]
