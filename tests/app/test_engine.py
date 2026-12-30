import os
import shutil
import signal
import sqlite3
import sys
import time

import pytest

from audioqa.app.downloads import Item
from audioqa.app.engine import PROBLEM, PROBLEM_DISK, TOO_SLOW
from audioqa.app.errors import DISK_FULL, JobError
from audioqa.app.events import EventBus
from audioqa.app.gpu_check import GpuStatus
from audioqa.app.process import WorkerProcess

import fake_models
from app_helpers import wait_for

needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")


@pytest.fixture(autouse=True)
def enough_disk_space(monkeypatch):
    monkeypatch.setattr("audioqa.app.downloads.check_space", lambda *_: None)


@pytest.fixture
def started(make_engine):
    engines = []

    def start(**options):
        engine = make_engine(**options)
        engines.append(engine)
        engine.start()
        return engine

    yield start
    for engine in engines:
        engine.stop()


def missing_from(paths, *names):
    return lambda: [Item(n, n, 1000) for n in names if not (paths.state / f"{n}.fake").exists()]


def test_setup_downloads_what_is_missing(started, paths):
    engine = started(find_missing=missing_from(paths, "speech", "answers"))
    wait_for(lambda: engine.snapshot["setup"]["status"] == "needed")
    assert not engine.ready
    engine.start_setup()
    wait_for(lambda: engine.snapshot["setup"]["status"] == "ready")
    assert engine.ready


def test_failed_setup_can_continue(started, paths):
    engine = started(find_missing=missing_from(paths, "speech", "ranking"))
    wait_for(lambda: engine.snapshot["setup"]["status"] == "needed")
    engine.start_setup()
    wait_for(lambda: engine.snapshot["setup"]["status"] == "failed")
    assert engine.snapshot["setup"]["error"] == "The download stopped."
    (paths.state / "ranking.fake").touch()
    engine.start_setup()
    wait_for(lambda: engine.snapshot["setup"]["status"] in ("ready", "failed"))


def test_unsupported_computer_runs_no_jobs(started, tmp_path):
    engine = started(gpu=GpuStatus(False, None, None, "No card."))
    engine.db.add_import("a", "a.wav", tmp_path / "a.wav")
    engine.wake()
    assert not engine.ready
    assert engine.db.imports()[0]["status"] == "queued"


@needs_ffmpeg
def test_interrupted_import_starts_again(started, paths, tone):
    upload = paths.uploads / "a.wav"
    upload.write_bytes(tone())
    stray = paths.uploads / "stray.wav"
    stray.touch()
    from audioqa.app.database import Database

    db = Database(paths.database)
    db.add_import("a", "Meeting.wav", upload)
    db.set_import("a", "running")
    engine = started()
    wait_for(lambda: engine.db.recordings())
    assert engine.db.recordings()[0]["name"] == "Meeting.wav"
    assert not stray.exists()
    assert engine.db.stage_costs()["asr"] > 0


@needs_ffmpeg
def test_new_recording_does_not_wait_for_early_loading(started, paths, tone, monkeypatch):
    monkeypatch.setenv("FAKE_PREPARE_S", "60")
    engine = started()
    for name, seconds in (("a.wav", 6), ("b.wav", 7)):
        path = paths.uploads / name
        path.write_bytes(tone(seconds))
        engine.add_import(name, path)
        wait_for(lambda: not engine.db.imports())
        wait_for(lambda: engine._current == "prepare")
    assert len(engine.db.recordings()) == 2


def test_worker_process_stops(paths):
    process = WorkerProcess(fake_models.models_main, paths.root)
    list(process.run({"type": "prepare", "host": ""}, lambda: False))
    assert process.running
    process.stop()
    assert not process.running


def add_file(engine, paths, name, data):
    path = paths.uploads / name
    path.write_bytes(data)
    return engine.add_import(name, path)


@needs_ffmpeg
def test_database_error_pauses_the_work_and_does_not_end_it(started, paths, tone):
    engine = started(retry_s=0.1)
    real = engine.db.next_question

    def broken():
        raise sqlite3.OperationalError("disk I/O error")

    engine.db.next_question = broken
    engine.wake()
    wait_for(lambda: engine.snapshot["problem"] == PROBLEM)
    add_file(engine, paths, "a.wav", tone())
    engine.db.next_question = real
    wait_for(lambda: engine.db.recordings())
    assert engine.snapshot["problem"] is None


@needs_ffmpeg
def test_full_disk_fails_the_recording_and_the_work_continues(started, paths, tone):
    engine = started(retry_s=0.1)
    real_add, real_set, full = engine.db.add_recording, engine.db.set_import, []

    def add_recording(*_):
        full.append(True)
        raise sqlite3.OperationalError("database or disk is full")

    def set_import(*args):
        if full:
            raise sqlite3.OperationalError("database or disk is full")
        real_set(*args)

    engine.db.add_recording, engine.db.set_import = add_recording, set_import
    first = add_file(engine, paths, "first.wav", tone())
    wait_for(lambda: engine.snapshot["problem"] == PROBLEM_DISK)
    assert list((paths.media / "wav").iterdir()) == []
    engine.db.add_recording, engine.db.set_import = real_add, real_set
    add_file(engine, paths, "next.wav", tone(9))
    wait_for(lambda: [r["name"] for r in engine.db.recordings()] == ["next.wav"])
    [left] = engine.db.imports()
    assert (left["id"], left["status"], left["error"]) == (first, "failed", DISK_FULL)
    assert engine.snapshot["problem"] is None
    engine.retry_import(first)
    wait_for(lambda: len(engine.db.recordings()) == 2)
    assert engine.db.imports() == []


@needs_ffmpeg
def test_question_fails_when_its_answer_cannot_be_saved(started, paths, tone):
    engine = started(retry_s=0.1)
    add_file(engine, paths, "a.wav", tone())
    [recording] = wait_for(engine.db.recordings)

    def answer_question(*_):
        raise sqlite3.OperationalError("database or disk is full")

    engine.db.answer_question = answer_question
    question = engine.add_question(recording["id"], "What about the budget?", [recording["id"]])
    wait_for(lambda: engine.db.question(question)["status"] == "failed")
    assert engine.db.question(question)["error"] == DISK_FULL


def test_quit_releases_the_answer_model_after_the_models_stopped(make_engine):
    engine = make_engine()
    engine.start()
    order = []
    engine._models.stop = lambda: order.append("models")
    engine.runtime.release = lambda: order.append("release")
    engine.runtime.stop = lambda: order.append("server")
    engine.stop()
    assert order[-3:] == ["models", "release", "server"]


def test_engine_stops_while_it_waits_for_the_library(make_engine):
    engine = make_engine(retry_s=60)

    def broken():
        raise sqlite3.OperationalError("disk I/O error")

    engine.db.next_question = broken
    engine.start()
    wait_for(lambda: engine.snapshot["problem"])
    engine.stop()
    assert not engine._thread.is_alive()


@needs_ffmpeg
@pytest.mark.skipif("sys.platform == 'win32'")
def test_shutdown_during_an_import_starts_it_again_later(make_engine, started, paths, tone):
    engine = make_engine()
    engine.start()
    add_file(engine, paths, "slow.wav", tone())
    wait_for(lambda: (engine.snapshot["progress"] or {}).get("stage") == "asr")
    os.kill(engine._models._process.pid, signal.SIGTERM)
    time.sleep(1)
    assert engine.db.imports()[0]["status"] == "running"
    engine.stop()
    assert engine.db.imports()[0]["status"] == "running"
    later = started()
    wait_for(lambda: (later.snapshot["progress"] or {}).get("stage") == "asr")


@pytest.mark.skipif("sys.platform == 'win32'")
def test_models_that_the_system_ends_without_a_shutdown_fail_the_job(paths, monkeypatch):
    monkeypatch.setattr("audioqa.app.process.SHUTDOWN_S", 0.3)
    process = WorkerProcess(fake_models.models_main, paths.root)
    list(process.run({"type": "prepare", "host": ""}, lambda: False))
    os.kill(process._process.pid, signal.SIGTERM)
    process._process.join()
    process._start = lambda: None
    monkeypatch.setattr(WorkerProcess, "running", property(lambda self: False))
    monkeypatch.setattr(WorkerProcess, "stop", lambda self: None)
    with pytest.raises(JobError, match="stopped unexpectedly"):
        list(process.run({"type": "prepare", "host": ""}, lambda: False))


def test_crash_on_a_full_disk_is_explained(paths, monkeypatch):
    process = WorkerProcess(fake_models.models_main, paths.root)
    monkeypatch.setattr("audioqa.app.process.no_space", lambda folder: folder == paths.root)
    with pytest.raises(JobError, match="disk is full"):
        list(process.run({"type": "exit"}, lambda: False))


@needs_ffmpeg
def test_answer_that_takes_too_long_is_stopped(started, paths, tone):
    engine = started(answer_limit_s=0.5)
    add_file(engine, paths, "a.wav", tone())
    [recording] = wait_for(engine.db.recordings)
    slow = engine.add_question(recording["id"], "a slow question", [recording["id"]])
    following = engine.add_question(recording["id"], "What about the budget?", [recording["id"]])
    wait_for(lambda: engine.db.question(following)["status"] == "done")
    assert engine.db.question(slow)["status"] == "failed"
    assert engine.db.question(slow)["error"] == TOO_SLOW
    assert engine.runtime.stops == 1


@needs_ffmpeg
@pytest.mark.parametrize("damage", ["deleted", "damaged", "old passages"])
def test_search_index_is_made_again(started, make_engine, paths, tone, damage):
    engine = make_engine()
    engine.start()
    add_file(engine, paths, "a.wav", tone())
    [recording] = wait_for(engine.db.recordings)
    engine.stop()
    if damage == "old passages":
        db = sqlite3.connect(paths.index)
        db.execute("UPDATE chunks SET text=?", ("word " * 600,))
        db.commit()
        db.close()
    else:
        for file in paths.root.glob("index.sqlite*"):
            file.unlink()
        if damage == "damaged":
            paths.index.write_bytes(b"this is not a database" * 1000)
    engine = started()
    question = engine.add_question(recording["id"], "How did the team get back under budget?", [recording["id"]])
    wait_for(lambda: engine.db.question(question)["status"] in ("done", "failed"))
    assert engine.db.question(question)["outcome"] == "answered"
    assert engine._unindexed([recording["id"]]) == []


@needs_ffmpeg
def test_search_index_is_made_again_without_a_question(make_engine, started, paths, tone):
    engine = make_engine()
    engine.start()
    add_file(engine, paths, "a.wav", tone())
    [recording] = wait_for(engine.db.recordings)
    engine.stop()
    for file in paths.root.glob("index.sqlite*"):
        file.unlink()
    engine = started()
    wait_for(lambda: engine._unindexed([recording["id"]]) == [])


@needs_ffmpeg
@pytest.mark.skipif(sys.platform == "win32", reason="Windows does not delete a file that is open")
def test_search_index_that_disappears_while_the_application_runs(started, paths, tone):
    engine = started()
    add_file(engine, paths, "a.wav", tone())
    [recording] = wait_for(engine.db.recordings)
    wait_for(lambda: engine._current is None)
    for file in paths.root.glob("index.sqlite*"):
        file.unlink()
    question = engine.add_question(recording["id"], "How did the team get back under budget?", [recording["id"]])
    wait_for(lambda: engine.db.question(question)["status"] in ("done", "failed"))
    assert engine.db.question(question)["outcome"] == "answered"


def test_files_that_no_recording_uses_are_removed(started, paths):
    folder = paths.media / "wav"
    folder.mkdir(parents=True)
    (folder / f"{'a' * 16}.wav").touch()
    (folder / f"{'b' * 16}.wav.part").touch()
    engine = started()
    wait_for(lambda: engine._current is None and list(folder.iterdir()) == [])


def test_setup_can_pause_and_continue(started, paths, monkeypatch):
    monkeypatch.setenv("FAKE_DOWNLOAD_S", "30")
    engine = started(find_missing=missing_from(paths, "speech"))
    wait_for(lambda: engine.snapshot["setup"]["status"] == "needed")
    engine.start_setup()
    wait_for(lambda: engine.snapshot["setup"]["items"][0]["done"] > 0)
    engine.cancel_setup()
    wait_for(lambda: engine.snapshot["setup"]["status"] == "needed")
    monkeypatch.setenv("FAKE_DOWNLOAD_S", "0")
    engine.start_setup()
    wait_for(lambda: engine.snapshot["setup"]["status"] == "ready")


@needs_ffmpeg
def test_only_questions_with_an_answer_are_suggested(started, paths, tone, monkeypatch):
    engine = started(suggest=True)
    add_file(engine, paths, "a.wav", tone())
    [recording] = wait_for(engine.db.recordings)
    wait_for(lambda: engine._current is None)
    assert engine.db.suggestions(recording["id"]) == []
    monkeypatch.setattr(EventBus, "listeners", 1)
    engine.wake()
    wait_for(lambda: len(engine.db.suggestions(recording["id"])) == 2 and engine._current is None)
    assert engine.db.next_suggestion() is None and engine.db.next_without_suggestions() is None
    assert engine.db.suggestions(recording["id"]) == ["Why did the team change the case to plastic?",
                                                      "How many euros over budget were they?"]


@needs_ffmpeg
def test_correction_during_indexing_is_not_lost(started, paths, tone):
    engine = started()
    add_file(engine, paths, "a.wav", tone())
    [recording] = wait_for(engine.db.recordings)
    wait_for(lambda: engine._current is None)
    real, corrected_once = engine._models.run, []

    def run(job, cancelled):
        if job["type"] == "index" and not corrected_once:
            corrected_once.append(True)
            engine.correct_line(recording["id"], 2, "Slight problem, we were five euros over budget.")
        yield from real(job, cancelled)

    engine._models.run = run
    engine.correct_line(recording["id"], 2, "Slight problem, we were six euros over budget.")
    for _ in range(2):
        question = engine.add_question(recording["id"], "How did the team get back under budget?", [recording["id"]])
        wait_for(lambda question=question: engine.db.question(question)["status"] in ("done", "failed"))
    with sqlite3.connect(paths.index) as index:
        text = " ".join(r[0] for r in index.execute("SELECT text FROM chunks"))
    index.close()
    assert "five euros" in text and "six euros" not in text


@needs_ffmpeg
def test_stop_while_questions_are_suggested_keeps_them_for_later(make_engine, paths, tone, monkeypatch):
    engine = make_engine(suggest=True)
    engine.start()
    add_file(engine, paths, "a.wav", tone())
    [recording] = wait_for(engine.db.recordings)
    monkeypatch.setattr(EventBus, "listeners", 1)
    waiting = []

    def run(job, cancelled):
        if job["type"] != "suggest":
            return
        waiting.append(True)
        while not cancelled():
            pass
        yield from ()

    engine._models.run = run
    engine.wake()
    wait_for(lambda: waiting)
    engine.stop()
    assert engine.db.next_without_suggestions() == recording["id"]


@needs_ffmpeg
def test_answer_model_reads_the_names_that_the_user_gave(started, paths, tone):
    engine = started()
    for name, frequency in (("a.wav", 440), ("b.wav", 550)):
        add_file(engine, paths, name, tone(frequency=frequency))
        wait_for(lambda name=name: any(r["name"] == name for r in engine.db.recordings()))
    first, second = (next(r["id"] for r in engine.db.recordings() if r["name"] == name) for name in ("a.wav", "b.wav"))
    engine.db.set_speaker_name(first, "SPEAKER_01", "Asha")

    def passages_for(text):
        question = engine.add_question(first, text, [first, second])
        assert wait_for(lambda: engine.db.question(question)["status"] == "done")
        return (paths.media / "prompt.txt").read_text(encoding="utf-8").split("\n\n")

    of_asha = passages_for("What did Asha say about the prototype?")
    assert any("recording: a.wav" in p for p in of_asha) and not any("recording: b.wav" in p for p in of_asha)
    passages = passages_for("What did the prototype give us?")
    of_first, of_second = (next(p for p in passages if f"recording: {name}" in p) for name in ("a.wav", "b.wav"))
    assert "\nAsha: The prototype gave us" in of_first and "\nSpeaker 1: Okay, so" in of_first
    assert "\nSpeaker 2: The prototype gave us" in of_second and "Asha" not in of_second
    assert "SPEAKER_" not in "".join(passages)
