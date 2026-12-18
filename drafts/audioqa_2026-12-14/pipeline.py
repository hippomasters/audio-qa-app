"""End-to-end orchestration. Public contract:

>>> p = Pipeline("data")
>>> rec = p.ingest("talk.mp3")      # {'recording_id', 'segments': [{'id','speaker','start','end','text'}], ...}
>>> p.ask("What is stemming?")      # {'answer', 'answerable', 'citations', 'retrieved', 'timings'}
>>> p.retrieve("stemming", k=10)    # [{'chunk_id','recording_id','start','end','score','text'}]

All model components are injectable (tests pass fakes); by default they are created
lazily and cached for the life of the process. Heavy stages share one lock so an
8 GB GPU only ever holds one large model at a time.
"""

from __future__ import annotations

import logging
import os
import re
import shutil
import threading
import time
from collections.abc import Callable
from pathlib import Path

from . import chunk as chunk_mod
from . import verify as verify_mod
from .align import align
from .config import Settings
from .ingest import IngestError, check_extension, content_hash, is_recording_id, safe_filename, to_wav
from .library import Library

log = logging.getLogger(__name__)

Progress = Callable[[str, float], None]
_LABEL = re.compile(r"^(SPEAKER_\d+):", re.M)


class Cancelled(Exception):
    pass


class Pipeline:
    def __init__(
        self,
        data_dir: str,
        *,
        settings: Settings | None = None,
        transcriber: Callable | None = None,
        diarizer: Callable | None = None,
        embeddings=None,
        reranker=None,
        generator=None,
        release_models: Callable[[str], None] | None = None,
    ):
        self.settings = settings or Settings()
        self.data_dir = Path(data_dir).resolve()
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.library = Library(self.data_dir / "library.sqlite3")
        self._transcriber = transcriber
        self._diarizer = diarizer
        self._embeddings = embeddings
        self._reranker = reranker
        self._generator = generator
        self._release = release_models
        self._own_asr = transcriber is None
        self._own_diar = diarizer is None
        self._index = None
        self._init_lock = threading.Lock()
        self.gpu_lock = threading.RLock()

    # -- lazily created components --------------------------------------------------------
    @property
    def transcriber(self) -> Callable:
        if self._transcriber is None:
            from . import asr

            self._transcriber = lambda wav, progress=None, cancel=None: asr.transcribe(
                wav, progress=progress, cancel=cancel, settings=self.settings)
        return self._transcriber

    @property
    def diarizer(self) -> Callable:
        if self._diarizer is None:
            from . import diarize

            self._diarizer = lambda wav, **kw: diarize.diarize(wav, settings=self.settings, **kw)
        return self._diarizer

    @property
    def reranker(self):
        if self._reranker is None:
            from .rerank import CrossEncoderReranker

            self._reranker = CrossEncoderReranker(self.settings.rerank_model)
        return self._reranker

    @property
    def generator(self):
        if self._generator is None:
            from .generate import OllamaGenerator

            self._generator = OllamaGenerator(self.settings)
        return self._generator

    @property
    def index(self):
        with self._init_lock:
            if self._index is None:
                from .index import BGEEmbeddings, HybridIndex

                emb = self._embeddings or BGEEmbeddings(self.settings.embed_model)
                self._index = HybridIndex(self.data_dir / "chroma", emb, self.library.chunks)
        return self._index

    def _release_stage(self, stage: str) -> None:
        if self._release is not None:
            self._release(stage)
            return
        if stage == "asr" and self._own_asr:
            from . import asr

            asr.unload()
        elif stage == "diarize" and self._own_diar:
            from . import diarize

            diarize.unload()

    def _unload_llm(self) -> None:
        unload = getattr(self.generator, "unload", None)
        if unload:
            unload()

    # -- ingest ---------------------------------------------------------------------------
    def recording_dir(self, rec_id: str) -> Path:
        if not is_recording_id(rec_id):
            raise IngestError("invalid recording id")
        return self.data_dir / "recordings" / rec_id

    def audio_path(self, rec_id: str) -> Path:
        return self.recording_dir(rec_id) / "audio.wav"

    def ingest(
        self,
        path: str,
        *,
        filename: str | None = None,
        progress: Progress | None = None,
        cancel: Callable[[], bool] | None = None,
        num_speakers: int | None = None,
        force: bool = False,
    ) -> dict:
        """Process one audio/video file. Idempotent: same content -> same recording id."""
        report = progress or (lambda stage, frac: None)
        is_cancelled = cancel or (lambda: False)

        def checkpoint() -> None:
            if is_cancelled():
                raise Cancelled()

        src = Path(path)
        if not src.is_file():
            raise IngestError("file not found")
        name = safe_filename(filename or src.name)
        check_extension(name)
        if src.stat().st_size > self.settings.max_upload_bytes:
            raise IngestError(f"file larger than {self.settings.max_upload_mb} MB")

        timings: dict[str, float] = {}
        t_all = time.perf_counter()
        t = time.perf_counter()
        rec_id = content_hash(src)
        existing = self.library.get_recording(rec_id)
        if existing and existing["status"] == "ready" and not force:
            report("done", 1.0)
            return self._recording_result(rec_id, cached=True)

        self.library.upsert_recording(rec_id, name, status="processing")
        try:
            report("convert", 0.0)
            wav = self.audio_path(rec_id)
            duration = to_wav(src, wav)
            if duration > self.settings.max_duration_s:
                raise IngestError("recording is longer than the configured limit")
            timings["convert"] = time.perf_counter() - t
            self.library.upsert_recording(rec_id, name, duration=duration)
            checkpoint()

            with self.gpu_lock:
                self._unload_llm()  # free the GPU for Whisper/pyannote
                report("transcribe", 0.0)
                t = time.perf_counter()
                words = self.transcriber(str(wav), progress=lambda f: report("transcribe", f),
                                         cancel=is_cancelled)
                timings["transcribe"] = time.perf_counter() - t
                self._release_stage("asr")
                checkpoint()

                report("diarize", 0.0)
                t = time.perf_counter()
                turns = self.diarizer(str(wav), num_speakers=num_speakers)
                timings["diarize"] = time.perf_counter() - t
                self._release_stage("diarize")
                checkpoint()

                t = time.perf_counter()
                segments = align(words, turns)
                chunks = chunk_mod.chunk_segments(segments, rec_id)
                timings["align_chunk"] = time.perf_counter() - t

                report("index", 0.0)
                t = time.perf_counter()
                old = [c["chunk_id"] for c in self.library.chunks([rec_id])]
                self.index.delete(old)
                self.library.save_transcript(rec_id, segments, chunks)
                self.index.add(chunks)
                timings["index"] = time.perf_counter() - t

            timings["total"] = time.perf_counter() - t_all
            diar = self._diarization_status() if self._own_diar else "custom"
            asr_model = self._asr_model() if self._own_asr else "custom"
            self.library.upsert_recording(
                rec_id, name, status="ready", timings={k: round(v, 3) for k, v in timings.items()},
                diarization=diar, asr_model=asr_model, language=self._asr_language(),
            )
            report("done", 1.0)
            return self._recording_result(rec_id)
        except Cancelled:
            self.library.upsert_recording(rec_id, name, status="cancelled")
            raise
        except Exception:
            self.library.upsert_recording(rec_id, name, status="failed")
            raise

    @staticmethod
    def _diarization_status() -> str | None:
        try:
            from . import diarize

            return diarize.last_status.get("mode")
        except Exception:
            return None

    @staticmethod
    def _asr_model() -> str | None:
        try:
            from . import asr

            return asr.last_info.get("model")
        except Exception:
            return None

    @staticmethod
    def _asr_language() -> str | None:
        try:
            from . import asr

            return asr.last_info.get("language")
        except Exception:
            return None

    def _recording_result(self, rec_id: str, cached: bool = False) -> dict:
        rec = self.library.get_recording(rec_id) or {}
        return {
            "recording_id": rec_id,
            "filename": rec.get("filename"),
            "duration": rec.get("duration"),
            "speakers": rec.get("speakers", {}),
            "segments": self.library.segments(rec_id),
            "timings": rec.get("timings", {}),
            "cached": cached,
        }

    # -- library operations ---------------------------------------------------------------
    def list_recordings(self) -> list[dict]:
        return self.library.list_recordings()

    def transcript(self, rec_id: str) -> dict:
        rec = self.library.get_recording(rec_id)
        if rec is None:
            raise KeyError(rec_id)
        names = rec["speakers"]
        segs = [dict(s, name=names.get(s["speaker"], s["speaker"])) for s in self.library.segments(rec_id)]
        return {**rec, "segments": segs}

    def rename_speaker(self, rec_id: str, label: str, name: str) -> bool:
        name = " ".join(name.split())[:60]
        if not name:
            raise ValueError("empty name")
        return self.library.rename_speaker(rec_id, label, name)

    def delete_recording(self, rec_id: str) -> None:
        ids = self.library.delete_recording(rec_id)
        self.index.delete(ids)
        shutil.rmtree(self.recording_dir(rec_id), ignore_errors=True)

    # -- question answering ---------------------------------------------------------------
    def _ready_ids(self, recording_ids: list[str] | None) -> list[str]:
        ready = [r["id"] for r in self.library.list_recordings() if r["status"] == "ready"]
        if recording_ids is None:
            return ready
        return [r for r in recording_ids if r in set(ready)]

    def retrieve(self, question: str, k: int = 10, recording_ids: list[str] | None = None,
                 timings: dict | None = None) -> list[dict]:
        timings = timings if timings is not None else {}
        ids = self._ready_ids(recording_ids)
        if not ids or not question.strip():
            return []
        with self.gpu_lock:
            t = time.perf_counter()
            fused = self.index.hybrid(question, max(self.settings.candidates, k), ids)
            timings["retrieve"] = time.perf_counter() - t
            chunks = self.library.chunks_by_id([cid for cid, _ in fused])
            cands = [(cid, rrf_score) for cid, rrf_score in fused if cid in chunks]
            t = time.perf_counter()
            scores = self.reranker.score(question, [chunks[cid]["text"] for cid, _ in cands])
            timings["rerank"] = time.perf_counter() - t
        out = []
        for (cid, rrf_score), score in zip(cands, scores, strict=True):
            c = chunks[cid]
            out.append({
                "chunk_id": cid, "recording_id": c["recording_id"], "start": c["start"], "end": c["end"],
                "score": float(score), "rrf": float(rrf_score), "speakers": c["speakers"], "text": c["text"],
            })
        out.sort(key=lambda r: -r["score"])
        return out[:k]

    def _display(self, chunk: dict, names_cache: dict) -> dict:
        rid = chunk["recording_id"]
        if rid not in names_cache:
            rec = self.library.get_recording(rid) or {}
            names_cache[rid] = (rec.get("speakers", {}), rec.get("filename", rid))
        names, filename = names_cache[rid]
        text = _LABEL.sub(lambda m: f"{names.get(m.group(1), m.group(1))}:", chunk["text"])
        speakers = [names.get(s, s) for s in chunk["speakers"]]
        return dict(chunk, text=text, speaker=", ".join(speakers), recording_name=filename)

    def ask(self, question: str, recording_ids: list[str] | None = None) -> dict:
        timings: dict[str, float] = {}
        t_all = time.perf_counter()
        question = (question or "").strip()[:2000]
        retrieved = self.retrieve(question, k=max(10, self.settings.context_chunks), recording_ids=recording_ids,
                                  timings=timings)
        names: dict = {}
        retrieved = [self._display(r, names) for r in retrieved]
        result = {"answer": verify_mod.REFUSAL, "answerable": False, "citations": [], "retrieved": retrieved,
                  "timings": timings, "reason": ""}
        if verify_mod.should_refuse_early([r["score"] for r in retrieved], self.settings.refuse_below):
            result["reason"] = "low-retrieval-score" if retrieved else "no-recordings"
        else:
            context = retrieved[: self.settings.context_chunks]
            t = time.perf_counter()
            with self.gpu_lock:
                llm = self.generator.generate(question, context)
            timings["generate"] = time.perf_counter() - t
            t = time.perf_counter()
            checked = verify_mod.verify(llm, [c["chunk_id"] for c in context])
            timings["verify"] = time.perf_counter() - t
            by_id = {c["chunk_id"]: c for c in context}
            result.update(answer=checked["answer"], answerable=checked["answerable"], reason=checked["reason"])
            result["citations"] = [
                {k: by_id[cid][k] for k in ("chunk_id", "recording_id", "start", "end", "speaker", "text",
                                            "score")}
                for cid in checked["citations"]
            ]
        timings["total"] = time.perf_counter() - t_all
        result["timings"] = {k: round(v, 4) for k, v in timings.items()}
        return result


def default_data_dir() -> str:
    return os.environ.get("AUDIOQA_DATA_DIR", str(Path.home() / ".local" / "share" / "audio-qa"))
