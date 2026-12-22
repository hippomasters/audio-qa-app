"""The models in GPU memory. Speech models and the answer model do not fit together, so they take turns.

While questions are answered, the answer model stays completely on the graphics card. The question embedder runs
on the processor, and the reranker streams its weights from main memory, one layer at a time.
"""

from __future__ import annotations

import functools
import logging
import threading
from collections.abc import Callable
from pathlib import Path

import numpy as np
from langchain_core.callbacks import BaseCallbackHandler

from audioqa import lc
from audioqa.config import Settings
from audioqa.gpu import free_gpu
from audioqa.ingest import ingest, read_wav
from audioqa.pipeline import Answer, Pipeline
from audioqa.retrieval import CHUNKERS, with_header
from audioqa.retrieval.embed import HFEmbedder
from audioqa.retrieval.rerank import QwenReranker
from audioqa.transcriber import Transcriber
from audioqa.transcript import Transcript

from . import ollama
from .downloads import RERANKER
from .errors import GPU_FULL, JobError
from .index import EMBEDDER, LibraryIndex
from .paths import Paths

log = logging.getLogger(__name__)
PEAK_BINS = 1000
CHAT_FORMAT_TOKENS = 128  # what Ollama adds around the messages: at most 67 in 1,478 saved prompts of the answer model
TOO_LONG = ("The text that was found for this question is too long for the answer model. This happens when one person speaks for a long "
            "time without a break.")
TOO_LONG_MANY = "The text that was found for this question is too long for the answer model. Select fewer recordings and ask again."


def is_out_of_memory(exc: BaseException) -> bool:
    return isinstance(exc, RuntimeError) and "out of memory" in str(exc).lower()


def loudness_peaks(audio: np.ndarray, bins: int = PEAK_BINS) -> list[float]:
    """Loudness of the recording in ``bins`` equal parts, 0 to 1, for the waveform."""
    if not len(audio):
        return []
    level = np.array([np.sqrt(np.mean(part**2)) for part in np.array_split(audio, min(bins, len(audio)))])
    top = np.percentile(level, 99)
    return np.round(np.clip(level / top, 0, 1), 3).tolist() if top > 0 else [0.0] * len(level)


class StreamedReranker(QwenReranker):
    """The pipeline's reranker with its weights in main memory. Each layer moves to the graphics card when it runs.

    Needs about 0.6 GB on the card for a moment instead of 1.8 GB all the time. The weights load in half precision
    directly: the constructor of the pipeline loads full precision on the processor, which needs 2 GB more main memory.
    """

    BATCHES = (10, 4, 1)

    def __init__(self, on_done: Callable[[], None]):
        import torch
        from accelerate import cpu_offload
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.device, self.max_length, self.on_done = "cuda", 1536, on_done
        self.tok = AutoTokenizer.from_pretrained(RERANKER, padding_side="left", local_files_only=True)
        self.model = AutoModelForCausalLM.from_pretrained(RERANKER, dtype=torch.float16, local_files_only=True).eval()
        self.yes, self.no = (self.tok.convert_tokens_to_ids(word) for word in ("yes", "no"))
        cpu_offload(self.model, execution_device=torch.device("cuda:0"))
        self.model.forward = functools.partial(self.model.forward, logits_to_keep=1, use_cache=False)

    def score(self, question: str, docs: list[str], batch_size: int | None = None) -> list[float]:
        for size in self.BATCHES:
            try:
                scores = super().score(question, docs, size)
                break
            except RuntimeError as exc:
                if not is_out_of_memory(exc):
                    raise
                log.warning("reranker: out of GPU memory at batch size %d", size)
                free_gpu()
        else:
            raise JobError(GPU_FULL)
        free_gpu()
        self.on_done()
        return scores


class QuestionEmbedder(HFEmbedder):
    """The pipeline's embedder on the processor in half precision: 2 GB less main memory, about 0.2 s more for a question."""

    def __init__(self, on_start: Callable[[], None]):
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.spec, self.device, self.max_length, self.dtype = EMBEDDER, "cpu", 512, torch.bfloat16
        self.on_start = on_start
        self.tok = AutoTokenizer.from_pretrained(EMBEDDER.hf_id, padding_side="left", local_files_only=True)
        self.model = AutoModel.from_pretrained(EMBEDDER.hf_id, dtype=self.dtype, local_files_only=True).eval()

    def encode_queries(self, questions: list[str], batch_size: int = 16) -> np.ndarray:
        self.on_start()
        return super().encode_queries(questions, batch_size)


class PromptSizeCheck(BaseCallbackHandler):
    """Refuse a prompt that does not fit in the context. Ollama may cut it without a message, and the answer is then wrong.

    ``tokenizer`` is the one of the reranker: it counts almost the same as the answer model, which has no tokenizer here.
    """

    raise_error = True  # without this LangChain only logs the error and sends the prompt

    def __init__(self, tokenizer, limit: int, message: str):
        self.tokenizer, self.limit, self.message = tokenizer, limit, message

    def on_chat_model_start(self, serialized, messages, **kwargs) -> None:
        size = sum(len(self.tokenizer.encode(m.content, add_special_tokens=False)) for batch in messages for m in batch)
        if size > self.limit:
            log.warning("the prompt has %d tokens, the limit is %d", size, self.limit)
            raise JobError(self.message)


class ModelHost:
    def __init__(self, paths: Paths):
        self.settings = Settings(cache_dir=paths.media, offline=True)
        self.transcriber = Transcriber(settings=self.settings)
        self.index = LibraryIndex(paths.index)
        self._embedder: QuestionEmbedder | None = None
        self._reranker: StreamedReranker | None = None
        self._stage: Callable[[str], None] = lambda stage: None

    # ---- a new recording
    def transcribe(self, path: Path, name: str, host: str | None, progress: Callable[[str, float], None],
                   on_audio: Callable[[str, float], bool]) -> tuple[Transcript, list[float]] | None:
        """Transcribe and index one file. ``on_audio(id, seconds)`` returns False to stop: the library has the recording."""
        progress("ingest", 0.0)
        recording = ingest(path, self.settings, name)
        if not on_audio(recording.id, recording.duration_s):
            return None
        peaks = loudness_peaks(read_wav(recording.wav_path)[0])

        def on_stage(stage: str, fraction: float) -> None:
            if stage == "ingest":
                return
            if stage == "diarize" and fraction == 0.0:
                self.transcriber.asr.unload()
                self.transcriber.diarizer.load()
            progress(stage, fraction)

        if host:
            ollama.unload_models(host)
        while True:
            try:
                progress("load", 0.0)
                self.transcriber.asr.load()
                transcript = self.transcriber.transcribe(path, on_stage, name)
                break
            except RuntimeError as exc:
                if not is_out_of_memory(exc):
                    raise
                if self.settings.asr_batch_size == 1:
                    raise JobError(GPU_FULL) from exc
                self.settings.asr_batch_size //= 2
                log.warning("speech models: out of GPU memory, batch size is now %d", self.settings.asr_batch_size)
            finally:
                self.transcriber.unload()
        if not transcript.segments:
            raise JobError("No speech was found in this file.")
        progress("index", 0.0)
        self._add_to_index(transcript)
        progress("index", 1.0)
        return transcript, peaks

    def _add_to_index(self, transcript: Transcript) -> None:
        chunks = CHUNKERS["turn500_o2"](transcript.segments, transcript.recording_id)
        texts = [with_header(c, transcript.name) for c in chunks]
        embedder = HFEmbedder(EMBEDDER, "cuda", 1024)
        try:
            vectors = embedder.encode_documents(texts, 16)
        except RuntimeError as exc:
            if not is_out_of_memory(exc):
                raise
            free_gpu()
            vectors = embedder.encode_documents(texts, 1)
        finally:
            embedder.unload()
        self.index.replace_recording(transcript.recording_id, transcript.name, transcript.duration_s, chunks, vectors, texts)

    # ---- questions
    def prepare_answers(self, host: str) -> None:
        """Load everything that a question needs. Returns at once when it is loaded."""
        failure: list[BaseException] = []

        def load_answer_model() -> None:
            try:
                ollama.load_model(host)
            except BaseException as exc:
                failure.append(exc)

        loader = threading.Thread(target=load_answer_model)
        loader.start()
        try:
            if self._embedder is None:
                self._embedder = QuestionEmbedder(lambda: self._stage("search"))
            if self._reranker is None:
                self._reranker = StreamedReranker(lambda: self._stage("write"))
        finally:
            loader.join()
        if failure:
            raise failure[0]

    def ask(self, question: str, recording_ids: list[str], names: dict[str, str], host: str, stage: Callable[[str], None]) -> Answer:
        self._stage = stage
        stage("load")
        self.prepare_answers(host)
        chat = lc.make_chat(ollama.ANSWER_MODEL, host, num_ctx=ollama.CONTEXT_TOKENS)
        limit = chat.num_ctx - chat.num_predict - CHAT_FORMAT_TOKENS
        chat.callbacks = [PromptSizeCheck(self._reranker.tok, limit, TOO_LONG if len(recording_ids) == 1 else TOO_LONG_MANY)]
        return Pipeline(self.index, self._embedder, chat, self._reranker, names=names).ask(question, recording_ids)
