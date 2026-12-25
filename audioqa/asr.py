"""Stage 2 - speech recognition with Cohere Transcribe 2.0 (decided model).

The processor splits long audio into chunks of at most 35 s at low-energy points. Chunks are
decoded in GPU batches of ``batch_size``. Word times come from the model's own alignment
head; the time offset of each chunk is added so times are relative to the file start.

Words that the alignment head could not time ("unaligned") are kept. Their times are
interpolated between the neighbouring timed words.
"""

from __future__ import annotations

from collections.abc import Callable

from .config import REVISIONS, Settings
from .gpu import free_gpu
from .transcript import Word

HOP_S = 0.01  # feature hop of the model (160 samples at 16 kHz)


def resolve_model_path(repo_id: str, offline: bool) -> str:
    from huggingface_hub import snapshot_download

    return snapshot_download(
        repo_id, revision=REVISIONS.get(repo_id), local_files_only=offline,
        allow_patterns=["*.json", "*.jinja", "*.safetensors", "*.yaml", "*.bin", "*.npz", "*.txt", "*.model"],
    )


def merge_unaligned(chunks: list[dict], unaligned: list[dict], chunk_end: float) -> list[tuple[str, float, float]]:
    """Merge timed words and unaligned words of one chunk into one ordered list.

    ``chunks``: ``{"text", "timestamp": (start, end)}`` in order. ``unaligned``: ``{"text", "index"}``
    where ``index`` is the position among timed and unaligned words together.
    Times of unaligned words are spread evenly between the neighbouring timed words.
    """
    total = len(chunks) + len(unaligned)
    slots: list[tuple[str, float, float] | None] = [None] * total
    texts_unaligned: dict[int, str] = {}
    for u in unaligned:
        idx = min(max(int(u["index"]), 0), total - 1)
        while idx in texts_unaligned:
            idx += 1
        texts_unaligned[idx] = u["text"]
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

    def transcribe(self, audio, progress: Callable[[float], None] | None = None) -> list[Word]:
        """``audio``: float32 numpy array, 16 kHz mono. Returns words with file-relative times."""
        import torch

        if self.model is None:
            self.load()
        proc, model = self.processor, self.model
        batch = proc.apply_transcription_request(audio, language="en", transcript_mode="verbatim")
        tensor_keys = [k for k in batch.keys() if k != "audio_chunk_index"]
        n_rows = batch["input_features"].shape[0]
        mask = batch["attention_mask"]
        durations = (mask.sum(-1) * HOP_S).tolist()
        offsets = [0.0]
        for d in durations[:-1]:
            offsets.append(offsets[-1] + d)
        bs = max(1, self.settings.asr_batch_size)
        words: list[Word] = []
        with torch.inference_mode():
            for lo in range(0, n_rows, bs):
                hi = min(lo + bs, n_rows)
                part = {k: batch[k][lo:hi].to(model.device) for k in tensor_keys}
                part["input_features"] = part["input_features"].to(model.dtype)
                out = model.generate(**part, return_alignment_logits=True)
                texts = proc.decode(out.sequences, skip_special_tokens=True)
                aligned = proc.align_word_timestamps(texts, out.alignment_logits, part["attention_mask"], language="en")
                for row, a in zip(range(lo, hi), aligned):
                    if not a["chunks"] and not a["unaligned_words"]:
                        continue
                    for text, s, e in merge_unaligned(a["chunks"], a["unaligned_words"], durations[row]):
                        if text.strip():
                            words.append(Word(text.strip(), round(offsets[row] + s, 3), round(offsets[row] + max(e, s), 3)))
                del out, part
                if progress:
                    progress(hi / n_rows)
        words.sort(key=lambda w: (w.start, w.end))
        return words
