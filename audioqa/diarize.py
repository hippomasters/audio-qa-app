"""Stage 3 - speaker diarization with NVIDIA Nemotron-3-Diarization (decided model).

The model returns speaker turns that may overlap in time (overlapped speech). Speaker ids are
integers; they are turned into ``S<n>`` labels here and renamed to SPEAKER_00... at the
alignment stage.
"""

from __future__ import annotations

from .align import Turn
from .asr import resolve_model_path
from .config import Settings
from .gpu import free_gpu


DIARIZERS = ("nemotron", "pyannote")


def build_diarizer(settings: Settings):
    """Diarizer chosen by ``settings.diarizer`` (``nemotron`` or ``pyannote``)."""
    name = settings.diarizer.strip().lower()
    if name == "nemotron":
        return NemotronDiarizer(settings)
    if name == "pyannote":
        from .baselines import PyannoteDiarizer

        return PyannoteDiarizer(settings)
    raise ValueError(f"Unknown diarizer {settings.diarizer!r}; use one of {DIARIZERS}")


class NemotronDiarizer:
    name = "nemotron-3-diarization"

    def __init__(self, settings: Settings | None = None):
        self.settings = settings or Settings()
        self.processor = None
        self.model = None
        self.device = "cuda"

    def load(self) -> None:
        if self.model is not None:
            return
        from transformers import AutoModelForAudioFrameClassification, AutoProcessor

        path = resolve_model_path(self.settings.nemotron_model, self.settings.offline)
        self.processor = AutoProcessor.from_pretrained(path)
        self.model = AutoModelForAudioFrameClassification.from_pretrained(
            path, device_map=self.device, use_kernels=False
        ).eval()

    def unload(self) -> None:
        self.model = None
        self.processor = None
        free_gpu()

    def logits(self, audio):
        """Per-frame speaker logits (10 ms frames) and the attention mask, on the GPU."""
        import torch

        if self.model is None:
            self.load()
        with torch.inference_mode():
            inputs = self.processor(audio, sampling_rate=16000).to(self.model.device, dtype=self.model.dtype)
            return self.model(**inputs).logits, inputs.attention_mask

    def turns_from_logits(self, logits, attention_mask, threshold: float | None = None) -> list[Turn]:
        """Speaker turns from the logits. A frame is speech of a speaker when its probability is above ``threshold``."""
        thr = self.settings.nemotron_threshold if threshold is None else threshold
        result = self.processor.extract_speaker_dict(logits, attention_mask, threshold=thr)[0]
        turns = [Turn(f"S{int(r['Speaker'])}", float(r["Start"]), float(r["End"])) for r in result]
        turns.sort(key=lambda t: (t.start, t.end))
        return turns

    def diarize(self, audio) -> list[Turn]:
        """``audio``: float32 numpy array, 16 kHz mono. Returns speaker turns (may overlap)."""
        logits, mask = self.logits(audio)
        return self.turns_from_logits(logits, mask)
