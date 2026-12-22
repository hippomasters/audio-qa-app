"""Setup, restart, idle behaviour and errors of the engine."""

import shutil
import sqlite3

import pytest

from audioqa.app.downloads import Item
from audioqa.app.engine import PROBLEM, PROBLEM_DISK
from audioqa.app.errors import DISK_FULL, JobError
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
    """Nothing can be saved when a recording is ready, not even that it failed."""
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
    assert list((paths.media / "wav").iterdir()) == []  # an unfinished recording does not keep its space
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


def test_engine_stops_while_it_waits_for_the_library(make_engine):
    engine = make_engine(retry_s=60)

    def broken():
        raise sqlite3.OperationalError("disk I/O error")

    engine.db.next_question = broken
    engine.start()
    wait_for(lambda: engine.snapshot["problem"])
    engine.stop()
    assert not engine._thread.is_alive()


def test_crash_on_a_full_disk_is_explained(paths, monkeypatch):
    process = WorkerProcess(fake_models.models_main, paths.root)
    monkeypatch.setattr("audioqa.app.process.no_space", lambda folder: folder == paths.root)
    with pytest.raises(JobError, match="disk is full"):
        list(process.run({"type": "exit"}, lambda: False))
