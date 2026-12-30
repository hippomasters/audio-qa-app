from __future__ import annotations

import functools
import logging
import sqlite3
import threading
import time
import uuid
from collections.abc import Callable, Iterable
from contextlib import closing
from pathlib import Path

from audioqa.transcript import Segment, Transcript
from audioqa.verify import UNSUPPORTED_TEXT

from . import downloads, gpu_check, ollama, worker
from .corrections import corrected
from .database import Database
from .errors import JobError, is_disk_full, job_message
from .estimate import Estimator
from .events import EventBus
from .exports import library_labels, link_speakers, show_speakers
from .index import LibraryIndex
from .locate import Source, remaining_lines, shares_words, supporting_lines, without_labels
from .paths import Paths
from .process import WorkerProcess

log = logging.getLogger(__name__)
IDLE_S = 30 * 60
RETRY_S = 5
ANSWER_LIMIT_S = 120
INDEX_DELAY_S = 20
SUGGESTION_CANDIDATES = 6
SAMPLE_PARTS, SAMPLE_WORDS = 5, 350

NOT_FOUND = "No answer was found in this recording."
NOT_FOUND_MANY = "No answer was found in the selected recordings."
PROBLEM_DISK = "The disk is full, so Audio Q&A cannot save its work. Free some disk space. The work then continues by itself."
PROBLEM = "Audio Q&A cannot use its library at the moment. It tries again every few seconds. If this message stays, restart Audio Q&A."
TOO_SLOW = "The answer model did not finish in 2 minutes, so the question was stopped. Try again."
UNUSABLE = "The answer model did not give a usable answer. Try again or ask in other words."


def outcome_of(reason: str | None) -> str:
    if reason is None:
        return "answered"
    if reason in ("model_flag", "no_evidence", "says_absent"):
        return "not_found"
    if reason in ("invalid_output", "empty_answer"):
        return "unusable"
    return "unsupported"


def sample_of(transcript: Transcript) -> str:
    segments = transcript.segments
    parts = []
    for n in range(SAMPLE_PARTS):
        lines: list[str] = []
        size = 0
        for s in segments[n * len(segments) // SAMPLE_PARTS:(n + 1) * len(segments) // SAMPLE_PARTS]:
            size += len(s.text.split())
            lines.append(s.text)
            if size >= SAMPLE_WORDS:
                break
        if lines:
            parts.append("\n".join(lines))
    return "\n[...]\n".join(parts)


class Engine:
    def __init__(self, paths: Paths, database: Database, bus: EventBus, models_target: Callable = worker.models_main,
                 download_target: Callable = worker.download_main, runtime: ollama.OllamaRuntime | None = None,
                 gpu: gpu_check.GpuStatus | None = None, find_missing: Callable | None = None, idle_s: float = IDLE_S,
                 retry_s: float = RETRY_S, answer_limit_s: float = ANSWER_LIMIT_S,
                 suggest: bool = True):
        self.paths, self.db, self.bus = paths, database, bus
        self.runtime = runtime or ollama.OllamaRuntime(paths)
        self.gpu = gpu or gpu_check.check()
        cards = gpu_check.list_gpus() if gpu is None else []
        best = gpu_check.best_gpu(cards) if len(cards) > 1 else None
        self._models = WorkerProcess(models_target, paths.root, best.uuid if best else None)
        self._downloads = WorkerProcess(download_target, paths.root)
        self._find_missing = find_missing or (lambda: downloads.missing(paths, self.runtime))
        self._idle_s, self._retry_s, self._answer_limit_s = idle_s, retry_s, answer_limit_s
        self._suggest = suggest
        self._to_index: list[str] = []
        self._index_after = 0.0
        self._changed: set[str] = set()
        self._wake = threading.Condition()
        self._stopping = False
        self._current: str | None = None
        self._cancelled: set[str] = set()
        self._prepare = False
        self._setup_requested = False
        self._setup = {"status": "checking", "error": None, "items": []}
        self._progress: dict | None = None
        self._owed: list[Callable[[], None]] = []
        self._problem: str | None = None
        self._thread = threading.Thread(target=self._loop, name="engine", daemon=True)

    def start(self) -> None:
        self.db.requeue_interrupted()
        self._remove_stray_uploads()
        self._owed += [self._remove_strays, self._clean_library, self._find_unindexed]
        self._thread.start()

    def _remove_stray_uploads(self) -> None:
        wanted = {Path(p) for p in self.db.import_paths()}
        for path in self.paths.uploads.glob("*"):
            if path not in wanted:
                path.unlink(missing_ok=True)

    def stop(self) -> None:
        with self._wake:
            self._stopping = True
            self._wake.notify_all()
        self._thread.join(timeout=30)
        self._models.stop()
        self._downloads.stop()
        self.runtime.release()
        self.runtime.stop()

    def wake(self) -> None:
        with self._wake:
            self._wake.notify_all()

    def prepare(self) -> None:
        with self._wake:
            self._prepare = True
            self._wake.notify_all()

    def cancel(self, job_id: str) -> None:
        with self._wake:
            if self._current != job_id:
                return
            self._cancelled.add(job_id)
            while self._current == job_id:
                self._wake.wait()

    @property
    def snapshot(self) -> dict:
        return {"setup": self._setup, "progress": self._progress, "problem": self._problem}

    @property
    def ready(self) -> bool:
        return self.gpu.supported and self._setup["status"] == "ready"

    def start_setup(self) -> None:
        with self._wake:
            if self._setup["status"] in ("needed", "failed"):
                self._setup_requested = True
                self._set_setup(status="running", error=None)
            self._wake.notify_all()

    def cancel_setup(self) -> None:
        self.cancel("setup")

    def _loop(self) -> None:
        if self.gpu.supported:
            self._check_setup()
        while not self._stopping:
            try:
                self._settle()
                if job := self._wait_for_job():
                    self._run(*job)
            except Exception as exc:
                self._pause(exc)

    def _wait_for_job(self) -> tuple[str, dict] | None:
        idle_since = time.monotonic()
        with self._wake:
            while not self._stopping:
                job = self._next()
                self._set_problem(None)
                if job:
                    self._current = job[1]["id"]
                    return job
                self._wake.wait(timeout=5)
                if self._models.running and time.monotonic() - idle_since > self._idle_s:
                    self._models.stop()
        return None

    def _run(self, kind: str, item: dict) -> None:
        try:
            try:
                getattr(self, f"_run_{kind}")(item)
            except Exception as exc:
                log.exception("job %s failed", kind)
                self._fail(kind, item["id"], job_message(exc, self.paths.root))
            self._settle()
        finally:
            with self._wake:
                self._progress = None
                self._current = None
                self._cancelled.discard(item["id"])
                self._wake.notify_all()

    def _settle(self) -> None:
        while self._owed:
            self._owed[0]()
            del self._owed[0]

    def _pause(self, exc: Exception) -> None:
        problem = PROBLEM_DISK if is_disk_full(exc, self.paths.root) else PROBLEM
        if problem != self._problem:
            log.error("the job thread cannot work", exc_info=exc)
        self._set_problem(problem)
        with self._wake:
            self._wake.wait_for(lambda: self._stopping, timeout=self._retry_s)

    def _set_problem(self, problem: str | None) -> None:
        if problem != self._problem:
            self._problem = problem
            self.bus.publish({"type": "problem", "problem": problem})

    def _next(self) -> tuple[str, dict] | None:
        if self._setup_requested:
            self._setup_requested = False
            return "setup", {"id": "setup"}
        if not self.ready:
            return None
        if question := self.db.next_question():
            return "question", question
        if waiting := self.db.next_import():
            return "import", waiting
        if self._to_index and time.monotonic() >= self._index_after:
            return "index", {"id": "index", "recording_id": self._to_index.pop(0)}
        if self._prepare:
            self._prepare = False
            if self.db.recordings():
                return "prepare", {"id": "prepare"}
        if self._suggest and self.bus.listeners and not self._to_index:
            if candidate := self.db.next_suggestion():
                return "check", {"id": "check", **candidate}
            if recording_id := self.db.next_without_suggestions():
                return "suggest", {"id": "suggest", "recording_id": recording_id}
        return None

    def _is_cancelled(self, job_id: str) -> Callable[[], bool]:
        return lambda: self._stopping or job_id in self._cancelled

    def _fail(self, kind: str, job_id: str, message: str) -> None:
        if not self._is_cancelled(job_id)():
            self._owed.append(functools.partial(self._save_failure, kind, job_id, message))

    def _save_failure(self, kind: str, job_id: str, message: str) -> None:
        if kind == "import":
            self.db.set_import(job_id, "failed", message)
            self.bus.publish({"type": "library"})
        elif kind == "question" and (question := self.db.question(job_id)):
            self.db.set_question(job_id, "failed", message)
            self.bus.publish({"type": "questions", "recording_id": question["recording_id"]})
        elif kind == "setup":
            self._set_setup(status="failed", error=message)

    def _report(self, event: dict) -> None:
        self._progress = event
        self.bus.publish(event)

    def _set_setup(self, **changes) -> None:
        self._setup = {**self._setup, **changes}
        self.bus.publish({"type": "setup", "setup": self._setup})

    def _check_setup(self) -> None:
        try:
            missing = self._find_missing()
        except Exception:
            log.exception("setup check failed")
            missing = downloads.items()
        items = [{"id": i.id, "label": i.label, "size": i.size, "done": 0} for i in missing]
        self._set_setup(status="needed" if items else "ready", items=items)

    def _run_setup(self, _: dict) -> None:
        cancelled = self._is_cancelled("setup")
        try:
            downloads.check_space(self.paths, sum(i["size"] for i in self._setup["items"]))
            for item in self._setup["items"]:
                job = {"type": "download", "item": item["id"], "size": item["size"]}
                if item["id"] == "answers":
                    job["host"] = self.runtime.ensure_running()
                for message in self._downloads.run(job, cancelled):
                    if message["type"] == "progress":
                        self._item_progress(item["id"], message["done"], message["total"])
                if cancelled():
                    break
        except JobError as exc:
            self._fail("setup", "setup", str(exc))
            return
        finally:
            self._downloads.stop()
        self._check_setup()

    def _item_progress(self, item_id: str, done: int, total: int) -> None:
        self._set_setup(items=[{**i, "done": done, "size": total} if i["id"] == item_id else i for i in self._setup["items"]])

    def add_import(self, name: str, path: Path) -> str:
        import_id = uuid.uuid4().hex
        self.db.add_import(import_id, name, path)
        self.bus.publish({"type": "library"})
        with self._wake:
            if self._current == "prepare":
                self._cancelled.add("prepare")
            self._wake.notify_all()
        return import_id

    def _run_import(self, item: dict) -> None:
        job_id, path = item["id"], Path(item["path"])
        self.db.set_import(job_id, "running")
        self.bus.publish({"type": "library"})
        estimator = Estimator(self.db.stage_costs())
        recording_id = result = None
        try:
            job = {"type": "transcribe", "path": str(path), "name": item["name"], "host": self.runtime.find()}
            for message in self._models.run(job, self._is_cancelled(job_id)):
                if message["type"] == "audio":
                    recording_id = message["recording_id"]
                    estimator.duration_s = message["duration_s"]
                    self._models.reply({"continue": self.db.recording(recording_id) is None})
                elif message["type"] == "progress":
                    estimator.update(message["stage"], message["fraction"])
                    self._report({"type": "progress", "import_id": job_id, "stage": message["stage"],
                                  "fraction": estimator.overall_fraction(), "remaining_s": estimator.remaining_s()})
                else:
                    result = message
            if result is None:
                return
            if result["duplicate"]:
                self.db.delete_import(job_id)
            else:
                self.db.add_recording(Transcript.from_dict(result["transcript"]), result["peaks"], estimator.learned_costs(), job_id,
                                      result["warning"])
        except JobError as exc:
            self._fail("import", job_id, str(exc))
            return
        finally:
            self._owed.insert(0, self._remove_strays)
        path.unlink(missing_ok=True)
        self.bus.publish({"type": "library"})
        self.bus.publish({"type": "added", "import_id": job_id, "recording_id": recording_id, "duplicate": result["duplicate"],
                          "name": item["name"]})
        self.prepare()

    def _remove_strays(self) -> None:
        known = {r["id"] for r in self.db.recordings()}
        for path in (self.paths.media / "wav").glob("*"):
            if path.name.split(".")[0] not in known:
                path.unlink(missing_ok=True)
        self._with_index(lambda index: [index.remove_recording(i) for i in index.recording_ids() - known])

    def _clean_library(self) -> None:
        for clean in (self.db.clean, functools.partial(self._with_index, LibraryIndex.clean)):
            try:
                clean()
            except (OSError, sqlite3.Error):
                log.warning("could not remove the remains of deleted text, the next start tries again", exc_info=True)

    def _remove_files(self, recording_id: str) -> None:
        try:
            self.paths.audio(recording_id).unlink(missing_ok=True)
        finally:
            with closing(LibraryIndex(self.paths.index)) as index:
                index.remove_recording(recording_id)

    def _with_index(self, action: Callable):
        if not self.paths.index.exists():
            self._models.stop()
        try:
            with closing(LibraryIndex(self.paths.index)) as index:
                return action(index)
        except sqlite3.OperationalError:
            raise
        except sqlite3.DatabaseError:
            log.exception("the search index is damaged and is made again")
        self._models.stop()
        for path in self.paths.root.glob(f"{self.paths.index.name}*"):
            path.unlink()
        with closing(LibraryIndex(self.paths.index)) as index:
            return action(index)

    def _unindexed(self, recording_ids: Iterable[str]) -> list[str]:
        return self._with_index(lambda index: [i for i in recording_ids if i in self._changed or not index.is_current(i)])

    def _find_unindexed(self) -> None:
        self._to_index = self._unindexed(r["id"] for r in self.db.recordings())

    def _run_index(self, item: dict) -> None:
        try:
            self._index_again([item["recording_id"]], self._is_cancelled(item["id"]))
        except JobError as exc:
            log.warning("could not prepare the search of a recording: %s", exc)

    def _index_again(self, recording_ids: list[str], cancelled: Callable[[], bool]) -> None:
        for recording_id in self._unindexed(recording_ids):
            self._changed.discard(recording_id)
            transcript = self.db.transcript(recording_id)
            if transcript is None or cancelled():
                continue
            job = {"type": "index", "transcript": transcript.to_dict(), "host": self.runtime.find()}
            try:
                for _ in self._models.run(job, cancelled):
                    pass
            finally:
                if self.db.recording(recording_id) is None:
                    with closing(LibraryIndex(self.paths.index)) as index:
                        index.remove_recording(recording_id)

    def remove_import(self, import_id: str) -> None:
        item = self.db.import_(import_id)
        if item is None:
            return
        self.cancel(import_id)
        self.db.delete_import(import_id)
        Path(item["path"]).unlink(missing_ok=True)
        self.bus.publish({"type": "library"})

    def retry_import(self, import_id: str) -> None:
        item = self.db.import_(import_id)
        if item and item["status"] == "failed":
            self.db.set_import(import_id, "queued")
            self.bus.publish({"type": "library"})
            self.wake()

    def delete_recording(self, recording_id: str) -> None:
        with self._wake:
            current = self._current
        if current and (question := self.db.question(current)) and recording_id in (question["recording_id"], *question["scope"]):
            self.cancel(current)
            self.db.delete_question(current)
        self.db.delete_recording(recording_id)
        self._remove_files(recording_id)
        self.bus.publish({"type": "library"})

    def _run_suggest(self, item: dict) -> None:
        recording_id = item["recording_id"]
        transcript = self.db.transcript(recording_id)
        if transcript is None:
            return
        questions: list[str] = []
        try:
            job = {"type": "suggest", "text": sample_of(transcript), "count": SUGGESTION_CANDIDATES, "host": self.runtime.for_answers()}
            for message in self._models.run(job, self._with_limit(self._is_cancelled(item["id"]))):
                questions = message.get("questions", [])
        except JobError as exc:
            log.warning("could not suggest questions: %s", exc)
        if not self._stopping:
            self.db.add_suggestions(recording_id, questions)

    def _run_check(self, item: dict) -> None:
        recording_id = item["recording_id"]
        good = False
        try:
            self._index_again([recording_id], self._is_cancelled(item["id"]))
            job = self._ask_job(item["question"], [recording_id])
            for message in self._models.run(job, self._with_limit(self._is_cancelled(item["id"]))):
                good = message["type"] == "done" and message["refusal_reason"] is None
        except JobError as exc:
            log.warning("could not check a suggested question: %s", exc)
        if self._stopping:
            return
        self.db.set_suggestion(recording_id, item["position"], good)
        if good:
            self.bus.publish({"type": "recording", "recording_id": recording_id})

    def _with_limit(self, cancelled: Callable[[], bool]) -> Callable[[], bool]:
        deadline = time.monotonic() + self._answer_limit_s
        return lambda: cancelled() or time.monotonic() > deadline

    def correct_line(self, recording_id: str, position: int, text: str) -> bool:
        transcript = self.db.transcript(recording_id)
        if transcript is None or not 0 <= position < len(transcript.segments):
            return False
        transcript.segments[position] = corrected(transcript.segments[position], text)
        self.db.change_transcript(transcript)
        self._changed.add(recording_id)
        with closing(LibraryIndex(self.paths.index)) as index:
            index.remove_recording(recording_id)
        with self._wake:
            self._index_after = time.monotonic() + INDEX_DELAY_S
            if recording_id not in self._to_index:
                self._to_index.append(recording_id)
        self.bus.publish({"type": "recording", "recording_id": recording_id})
        return True

    def _run_prepare(self, _: dict) -> None:
        try:
            for _message in self._models.run({"type": "prepare", "host": self.runtime.for_answers()}, self._is_cancelled("prepare")):
                pass
        except JobError as exc:
            log.warning("could not load the question models early: %s", exc)

    def add_question(self, recording_id: str, question: str, scope: list[str]) -> str:
        question_id = self.db.add_question(recording_id, link_speakers(question, library_labels(self.db, scope)), scope)
        self.bus.publish({"type": "questions", "recording_id": recording_id})
        self.wake()
        return question_id

    def retry_question(self, question_id: str) -> None:
        question = self.db.question(question_id)
        if question and question["status"] == "failed":
            self.db.set_question(question_id, "queued")
            self.bus.publish({"type": "questions", "recording_id": question["recording_id"]})
            self.wake()

    def remove_question(self, question_id: str) -> None:
        question = self.db.question(question_id)
        if question is None:
            return
        self.cancel(question_id)
        self.db.delete_question(question_id)
        self.bus.publish({"type": "questions", "recording_id": question["recording_id"]})

    def _names(self, recording_ids: list[str]) -> dict[str, dict]:
        return {"names": {r["id"]: r["name"] for r in self.db.recordings() if r["id"] in recording_ids},
                "labels": library_labels(self.db, recording_ids)}

    def _ask_job(self, question: str, recording_ids: list[str]) -> dict:
        return {"type": "ask", "question": question, "recording_ids": recording_ids, **self._names(recording_ids),
                "host": self.runtime.for_answers()}

    def _run_question(self, item: dict) -> None:
        [item] = show_speakers(self.db, [item], "question")
        job_id, home = item["id"], item["recording_id"]
        scope = item["scope"] or [home]
        self.db.set_question(job_id, "running")
        self.bus.publish({"type": "questions", "recording_id": home})
        cancelled = self._is_cancelled(job_id)
        deadline = [float("inf")]
        result = None
        try:
            if self._unindexed(scope):
                self._report({"type": "progress", "question_id": job_id, "stage": "index"})
                self._index_again(scope, cancelled)
            if cancelled():
                return
            job = self._ask_job(item["question"], scope)
            for message in self._models.run(job, lambda: cancelled() or time.monotonic() > deadline[0]):
                if message["type"] == "progress":
                    if message["stage"] != "load":
                        deadline[0] = min(deadline[0], time.monotonic() + self._answer_limit_s)
                    self._report({"type": "progress", "question_id": job_id, "stage": message["stage"]})
                else:
                    result = message
        except JobError as exc:
            self._fail("question", job_id, str(exc))
            return
        if result is None:
            if not cancelled():
                self.runtime.stop()
                self._fail("question", job_id, TOO_SLOW)
            return
        outcome = outcome_of(result["refusal_reason"])
        if outcome == "unusable":
            self._fail("question", job_id, UNUSABLE)
            return
        named = {c["recording_id"]: job["labels"][c["recording_id"]] for c in result["citations"]}
        texts = {"answered": link_speakers(result["answer"], named), "not_found": NOT_FOUND if len(scope) == 1 else NOT_FOUND_MANY,
                 "unsupported": UNSUPPORTED_TEXT}

        @functools.cache
        def source(recording_id: str) -> Source | None:
            transcript = self.db.transcript(recording_id)
            return Source(transcript) if transcript else None

        if outcome == "not_found":
            citations = [self._closest(source(c["recording_id"]), c, item["question"]) for c in result["closest"]]
        else:
            said = without_labels(result["answer"], (n for named in job["labels"].values() for n in named.values()))
            citations = [c for cited in result["citations"]
                         for c in self._citations(source(cited["recording_id"]), cited, item["question"], said)]
        self.db.answer_question(job_id, outcome, texts[outcome], [c for c in citations if c], result["timings"])
        self.bus.publish({"type": "questions", "recording_id": home})

    @staticmethod
    def _quote(cited: dict, lines: list[Segment]) -> dict:
        return {"recording_id": cited["recording_id"], "passage_start": cited["start"], "passage_end": cited["end"],
                "play_from": lines[0].start if lines else cited["start"],
                "lines": [{"speaker": s.speaker, "start": s.start, "end": s.end, "text": s.text} for s in lines]}

    def _citations(self, source: Source | None, cited: dict, question: str, answer: str) -> list[dict]:
        if source is None:
            return []
        lines = supporting_lines(source, cited["start"], cited["end"], question, answer)
        rest = remaining_lines(source, cited["start"], cited["end"], answer, lines)
        return [self._quote(cited, shown) for shown in ([lines, rest] if rest else [lines])]

    def _closest(self, source: Source | None, found: dict, question: str) -> dict | None:
        lines = supporting_lines(source, found["start"], found["end"], question, "") if source else []
        return self._quote(found, lines) if shares_words(lines, question) else None
