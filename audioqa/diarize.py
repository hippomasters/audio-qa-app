"""Stage 3 - speaker diarization with NVIDIA Nemotron-3-Diarization (decided model).

The model returns speaker turns that may overlap in time (overlapped speech). Speaker ids are
integers; they are turned into ``S<n>`` labels here and renamed to SPEAKER_00... at the
alignment stage.

The model reads a recording in chunks of 27 s and keeps a cache of the speakers, so the labels stay the same in the
whole file. For a recording longer than ``WHOLE_S``, or when the GPU is full, ``logits_in_steps`` runs the same chunks
one by one. Then only the features of one chunk exist at a time.
"""

from __future__ import annotations

import logging
from collections.abc import Callable

import numpy as np

from .align import Turn
from .asr import resolve_model_path
from .config import SAMPLE_RATE, Settings
from .gpu import SmallestStepFull, free_gpu, is_out_of_memory

log = logging.getLogger(__name__)
WHOLE_S = 3600  # longest audio that goes to the model in one call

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
    reports_progress = True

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

    def logits_in_steps(self, audio, progress: Callable[[float], None] | None = None):
        """The result of ``logits``, with a small and constant amount of memory.

        One step is one chunk of the model's offline mode: same chunk length, same context on both sides, same speaker
        cache sizes. The feature extractor uses no value of the whole file, so its frames can be computed in parts.
        """
        import torch
        from transformers.models.nemotron3_diarization.modeling_nemotron3_diarization import Nemotron3DiarizationSpeakerCache

        if self.model is None:
            self.load()
        config, extractor = self.model.config, self.processor.feature_extractor
        hop, half = extractor.hop_length, extractor.n_fft // 2
        factor = config.audio_config.subsampling_factor
        n_valid = len(audio) // hop
        n_frames = n_valid + 1  # the extractor adds one frame at the end and masks it
        n_embeds = -(-n_frames // factor)
        cache = Nemotron3DiarizationSpeakerCache(
            config.streaming_config, fifo_length=config.fifo_length, speaker_cache_update_period=config.speaker_cache_update_period)
        logits, masks = [], []
        with torch.inference_mode():
            for start in range(0, n_embeds, config.chunk_length):
                end = min(start + config.chunk_length, n_embeds)
                back = min(start, config.chunk_left_context)
                ahead = min(n_embeds, end + config.chunk_right_context) - end
                first, last = (start - back) * factor, min((end + ahead) * factor, n_frames)
                features = self._frames(audio, first, last, n_valid, hop, half)
                mask = torch.arange(first, last)[None] < n_valid
                out = self.model(
                    input_features=features.to(self.model.device, dtype=self.model.dtype), attention_mask=mask.to(self.model.device),
                    speaker_cache=cache, num_lookahead_frames=ahead, num_lookback_frames=back)
                cache = out.speaker_cache
                count = min(end * factor, n_frames) - start * factor
                logits.append(out.logits[:, :count])
                masks.append(mask[:, back * factor: back * factor + count])
                if progress:
                    progress(end / n_embeds)
        return torch.cat(logits, dim=1), torch.cat(masks, dim=1)

    def _frames(self, audio, first: int, last: int, n_valid: int, hop: int, half: int):
        """Feature frames ``first`` to ``last`` of the file, equal to those of one pass over the whole file."""
        import torch

        n = min(last, n_valid) - first
        rows = last - first
        if n <= 0:
            return torch.zeros(1, rows, self.model.config.audio_config.num_mel_bins)
        lo, hi = first * hop - half, (first + n - 1) * hop + half
        part = np.pad(audio[max(lo, 0): hi], (max(-lo, 0), 0))
        out = self.processor.feature_extractor(
            part, sampling_rate=SAMPLE_RATE, center=False, is_last_audio_chunk=hi > len(audio), return_tensors="pt").input_features[:, :n]
        return torch.nn.functional.pad(out, (0, 0, 0, rows - n))

    def turns_from_logits(self, logits, attention_mask, threshold: float | None = None) -> list[Turn]:
        """Speaker turns from the logits. A frame is speech of a speaker when its probability is above ``threshold``."""
        thr = self.settings.nemotron_threshold if threshold is None else threshold
        result = self.processor.extract_speaker_dict(logits, attention_mask, threshold=thr)[0]
        turns = [Turn(f"S{int(r['Speaker'])}", float(r["Start"]), float(r["End"])) for r in result]
        turns.sort(key=lambda t: (t.start, t.end))
        return turns

    def diarize(self, audio, progress: Callable[[float], None] | None = None) -> list[Turn]:
        """``audio``: float32 numpy array, 16 kHz mono. Returns speaker turns (may overlap)."""
        if len(audio) <= WHOLE_S * SAMPLE_RATE:
            try:
                return self.turns_from_logits(*self.logits(audio))
            except RuntimeError as exc:
                if not is_out_of_memory(exc):
                    raise
            free_gpu()
            log.warning("speaker model: out of GPU memory, the recording goes through it in steps")
        try:
            return self.turns_from_logits(*self.logits_in_steps(audio, progress))
        except RuntimeError as exc:
            if is_out_of_memory(exc):
                raise SmallestStepFull("speaker model: out of memory with one step") from exc
            raise
