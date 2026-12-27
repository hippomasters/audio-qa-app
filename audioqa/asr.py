"""Stage 2 - speech recognition with Cohere Transcribe 2.0 (decided model).

The processor splits long audio into chunks of at most 35 s at low-energy points. Chunks are
decoded in GPU batches of ``batch_size``. Word times come from the model's own alignment
head; the time offset of each chunk is added so times are relative to the file start.

Words that the alignment head could not time ("unaligned") are kept. Their times are
interpolated between the neighbouring timed words.

A recording longer than ``BLOCK_S`` goes through the processor in blocks, because the features of 4 hours
need more than 11 GB of RAM while they are computed. The chunks are the same as for the whole file. When the
GPU is full, only the batch that failed is done again, with half the size.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterator

import numpy as np

from .config import REVISIONS, SAMPLE_RATE, Settings
from .gpu import SmallestStepFull, free_gpu, is_out_of_memory
from .transcript import Word

log = logging.getLogger(__name__)
HOP_S = 0.01  # feature hop of the model (160 samples at 16 kHz)
BLOCK_S = 3600  # longest audio whose features are computed at once
SILENCE = 2 / 32768  # largest sample of a chunk without any sound (decoders give +-1 step for digital silence)

MODEL_FILES = ["*.json", "*.jinja", "*.safetensors", "*.yaml", "*.bin", "*.npz", "*.txt", "*.model"]


def resolve_model_path(repo_id: str, offline: bool) -> str:
    from huggingface_hub import snapshot_download

    return snapshot_download(repo_id, revision=REVISIONS.get(repo_id), local_files_only=offline, allow_patterns=MODEL_FILES)


def merge_unaligned(chunks: list[dict], unaligned: list[dict], chunk_end: float) -> list[tuple[str, float, float]]:
    """Merge timed words and unaligned words of one chunk into one ordered list.

    ``chunks``: ``{"text", "timestamp": (start, end)}`` in order. ``unaligned``: ``{"text", "index"}``
    where ``index`` is the position among timed and unaligned words together.
    A position that is taken or too high moves to the nearest free one, so that no word is lost.
    Times of unaligned words are spread evenly between the neighbouring timed words.
    """
    total = len(chunks) + len(unaligned)
    slots: list[tuple[str, float, float] | None] = [None] * total
    texts_unaligned: dict[int, str] = {}
    free_from = 0
    for left, u in zip(range(len(unaligned), 0, -1), sorted(unaligned, key=lambda u: int(u["index"]))):
        idx = min(max(int(u["index"]), free_from), total - left)
        texts_unaligned[idx] = u["text"]
        free_from = idx + 1
    timed = iter(chunks)
    for i in range(total):
        if i not in texts_unaligned:
            c = next(timed)
            slots[i] = (c["text"], float(c["timestamp"][0]), float(c["timestamp"][1]))
    out: list[tuple[str, float, float]] = []
    i = 0
    while i < total:
        if slots[i] is not None:
            out.append(slots[i])  # type: ignore[arg-type]
            i += 1
            continue
        j = i
        while j < total and slots[j] is None:
            j += 1
        left = out[-1][2] if out else 0.0
        right = slots[j][1] if j < total else chunk_end  # type: ignore[index]
        right = max(right, left)
        n = j - i
        step = (right - left) / n
        for k in range(n):
            out.append((texts_unaligned[i + k], left + k * step, left + (k + 1) * step))
        i = j
    return out


def has_sound(audio, start_s: float, length_s: float) -> bool:
    """False for a chunk of digital silence. The processor raises each chunk to the same level, so the model would get noise."""
    lo = round(start_s * SAMPLE_RATE)
    part = audio[lo: lo + round(length_s * SAMPLE_RATE)]
    return bool(len(part)) and float(np.abs(part).max()) > SILENCE


class CohereASR:
    name = "cohere-transcribe-2.0"

    def __init__(self, settings: Settings | None = None):
        self.settings = settings or Settings()
        self.processor = None
        self.model = None
        self.device = "cuda"

    def load(self) -> None:
        if self.model is not None:
            return
        import torch
        from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

        path = resolve_model_path(self.settings.cohere_model, self.settings.offline)
        self.processor = AutoProcessor.from_pretrained(path)
        # use_kernels=False: native PyTorch; the Hub kernels are not in the offline cache (bench/FAILURES.md).
        self.model = AutoModelForSpeechSeq2Seq.from_pretrained(
            path, dtype=torch.bfloat16, device_map=self.device, use_kernels=False
        ).eval()

    def unload(self) -> None:
        self.model = None
        self.processor = None
        free_gpu()

    def _blocks(self, audio) -> Iterator[tuple[dict, list[float], list[float]]]:
        """Model inputs with the start and the length (s) of each row, one hour of audio at a time.

        The processor cuts each chunk from the sound of the next 35 s only. So the chunks of a block are those of the
        whole file, except the last one, which ends where the block ends. The next block starts there again.
        """
        start, block = 0, int(BLOCK_S * SAMPLE_RATE)
        while start < len(audio):
            end = min(start + block, len(audio))
            batch = dict(self.processor.apply_transcription_request(audio[start:end], language="en", transcript_mode="verbatim"))
            batch.pop("audio_chunk_index", None)
            durations = (batch["attention_mask"].sum(-1) * HOP_S).tolist()
            if end < len(audio) and len(durations) > 1:
                durations.pop()
            offsets = [start / SAMPLE_RATE]
            for d in durations:
                offsets.append(offsets[-1] + d)
            yield batch, offsets[:-1], durations
            start = round(offsets[-1] * SAMPLE_RATE) if end < len(audio) else end

    def _decode(self, batch: dict, rows: list[int]) -> list[dict]:
        """Text and word times of some rows. The GPU tensors are free again when this returns or fails."""
        import torch

        with torch.inference_mode():
            index = slice(rows[0], rows[-1] + 1) if rows[-1] - rows[0] + 1 == len(rows) else rows
            part = {k: v[index].to(self.model.device) for k, v in batch.items()}
            part["input_features"] = part["input_features"].to(self.model.dtype)
            out = self.model.generate(**part, return_alignment_logits=True)
            texts = self.processor.decode(out.sequences, skip_special_tokens=True)
            return self.processor.align_word_timestamps(texts, out.alignment_logits, part["attention_mask"], language="en")

    def transcribe(self, audio, progress: Callable[[float], None] | None = None) -> list[Word]:
        """``audio``: float32 numpy array, 16 kHz mono. Returns words with file-relative times."""
        if self.model is None:
            self.load()
        size = max(1, self.settings.asr_batch_size)
        total_s = len(audio) / SAMPLE_RATE
        words: list[Word] = []
        for batch, offsets, durations in self._blocks(audio):
            rows = [r for r, (o, d) in enumerate(zip(offsets, durations)) if has_sound(audio, o, d)]
            lo = 0
            while lo < len(rows):
                part = rows[lo: lo + size]
                try:
                    aligned = self._decode(batch, part)
                except RuntimeError as exc:
                    if not is_out_of_memory(exc):
                        raise
                    if len(part) == 1:
                        raise SmallestStepFull("speech model: out of memory with one chunk") from exc
                    aligned = None
                if aligned is None:  # outside of the except block: the exception keeps the GPU tensors alive
                    free_gpu()
                    size = max(1, len(part) // 2)
                    log.warning("speech model: out of GPU memory, batch size is now %d", size)
                    continue
                for row, a in zip(part, aligned):
                    if not a["chunks"] and not a["unaligned_words"]:
                        continue
                    for text, s, e in merge_unaligned(a["chunks"], a["unaligned_words"], durations[row]):
                        if text.strip():
                            words.append(Word(text.strip(), round(offsets[row] + s, 3), round(offsets[row] + max(e, s), 3)))
                lo += len(part)
                if progress:
                    progress(min(1.0, (offsets[part[-1]] + durations[part[-1]]) / total_s))
        words.sort(key=lambda w: (w.start, w.end))
        return words
