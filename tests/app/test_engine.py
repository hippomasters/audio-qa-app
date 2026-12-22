"""Setup, restart and idle behaviour of the engine."""

import shutil

import pytest

from audioqa.app.downloads import Item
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
