import json
from types import SimpleNamespace

import pytest
from test_downloads import serve

from audioqa.app import downloads, ollama
from audioqa.app.errors import JobError

__all__ = ["serve"]
NOBODY = "http://127.0.0.1:9"


class Answers(dict):
    def __init__(self, version, *names, digest=None):
        super().__init__({"/api/version": json.dumps({"version": version}).encode(),
                          "/api/tags": json.dumps({"models": [{"name": n, "digest": digest} for n in names]}).encode()})
        self.asked = []

    def __getitem__(self, path):
        self.asked.append(path)
        return super().__getitem__(path)


@pytest.fixture(autouse=True)
def no_ollama(monkeypatch):
    monkeypatch.setattr(ollama, "DEFAULT_HOST", NOBODY)
    monkeypatch.setattr(ollama, "PRIVATE_HOST", NOBODY)
    monkeypatch.setattr(ollama.shutil, "which", lambda name: None)


def own_copy(paths):
    runtime = ollama.OllamaRuntime(paths)
    runtime.managed_program.parent.mkdir(parents=True)
    runtime.managed_program.touch()
    return runtime


def starts(monkeypatch, serve):
    started = []

    class Process:
        pid = 1

        def __init__(self, command, **_):
            started.append(command[0])
            monkeypatch.setattr(ollama, "PRIVATE_HOST", serve(Answers(ollama.VERSION, ollama.ANSWER_MODEL)))

    monkeypatch.setattr(ollama.subprocess, "Popen", Process)
    return started


@pytest.mark.parametrize("version, expected", [
    ("0.40.11", True), ("0.40.25", True), ("0.41.0-rc1", True), ("0.100.0", True), ("1.0.0", True), ("0.40.12-rc0", True),
    ("0.40.10", False), ("0.9.1", False), ("0.40.11-rc1", False), ("0.0.0", False),
    ("", False), ("new", False), ("0.41", False), (None, False),
])
def test_versions_are_compared_as_numbers(version, expected):
    assert ollama.MIN_VERSION == "0.40.11"
    assert ollama.recent(version) is expected


@pytest.mark.parametrize("version", ["0.9.1", "unknown"])
def test_setup_offers_the_engine_when_the_only_server_is_too_old(paths, serve, monkeypatch, version):
    old = Answers(version, ollama.ANSWER_MODEL)
    monkeypatch.setattr(ollama, "DEFAULT_HOST", serve(old))
    monkeypatch.setattr(downloads, "repository_ready", lambda *_: True)
    runtime = ollama.OllamaRuntime(paths)
    assert runtime.find() is None
    assert [i.id for i in downloads.missing(paths, runtime)] == ["runtime", "answers"]
    assert set(old.asked) == {"/api/version"}


def test_own_copy_is_used_next_to_an_old_server(paths, serve, monkeypatch):
    old = Answers("0.9.1", ollama.ANSWER_MODEL)
    monkeypatch.setattr(ollama, "DEFAULT_HOST", serve(old))
    runtime = own_copy(paths)
    started = starts(monkeypatch, serve)
    assert runtime.ensure_running() == ollama.PRIVATE_HOST
    assert started == [str(runtime.managed_program)] and set(old.asked) == {"/api/version"}


@pytest.mark.parametrize("output, usable", [
    ("Warning: could not connect to a running Ollama instance\nWarning: client version is 0.9.1\n", False),
    ("ollama version is 0.40.25\nWarning: client version is 0.9.1\n", False),
    ("Warning: could not connect to a running Ollama instance\nWarning: client version is 0.41.0-rc1\n", True),
    ("ollama version is 0.40.11\n", True),
    ("something else\n", False),
])
def test_an_old_program_on_the_path_is_not_used(paths, monkeypatch, output, usable):
    asked = []

    def run(command, env, **_):
        asked.append((command, env["OLLAMA_HOST"]))
        return SimpleNamespace(stdout=output, stderr="")

    monkeypatch.setattr(ollama.shutil, "which", lambda name: "/usr/bin/ollama")
    monkeypatch.setattr(ollama.subprocess, "run", run)
    runtime = ollama.OllamaRuntime(paths)
    assert runtime.program() == ("/usr/bin/ollama" if usable else None)
    assert runtime.installed() is usable
    assert asked[0] == (["/usr/bin/ollama", "--version"], "127.0.0.1:9")


def test_a_program_that_does_not_run_is_not_used(paths, monkeypatch):
    monkeypatch.setattr(ollama.shutil, "which", lambda name: str(paths.root / "nothing"))
    assert ollama.OllamaRuntime(paths).program() is None


def test_an_old_server_of_the_app_is_replaced(paths, serve, monkeypatch):
    monkeypatch.setattr(ollama, "PRIVATE_HOST", serve(Answers("0.9.1", ollama.ANSWER_MODEL)))
    runtime = own_copy(paths)
    started = starts(monkeypatch, serve)
    stopped = []

    def stop():
        stopped.append(True)
        monkeypatch.setattr(ollama, "PRIVATE_HOST", NOBODY)

    monkeypatch.setattr(runtime, "stop", stop)
    assert runtime.ensure_running() == ollama.PRIVATE_HOST
    assert stopped == [True] and started == [str(runtime.managed_program)]
    assert ollama.server_version(ollama.PRIVATE_HOST) == ollama.VERSION


def test_an_old_server_that_cannot_be_stopped_is_not_used(paths, serve, monkeypatch):
    monkeypatch.setattr(ollama, "PRIVATE_HOST", serve(Answers("0.9.1", ollama.ANSWER_MODEL)))
    runtime = own_copy(paths)
    started = starts(monkeypatch, serve)
    with pytest.raises(JobError, match="port"):
        runtime.ensure_running()
    assert started == []


@pytest.mark.parametrize("host, stopped", [(f"127.0.0.1:{ollama.PRIVATE_PORT}", True), (None, False), ("0.0.0.0:11434", False)])
def test_only_the_server_that_the_app_started_is_stopped(paths, monkeypatch, host, stopped):
    ended = []
    process = SimpleNamespace(name=lambda: "ollama", environ=lambda: {"OLLAMA_HOST": host} if host else {})
    monkeypatch.setattr(ollama.psutil, "Process", lambda pid: process)
    monkeypatch.setattr(ollama, "stop_process_tree", ended.append)
    runtime = ollama.OllamaRuntime(paths)
    (paths.state / "ollama.pid").write_text("123")
    runtime.stop()
    assert bool(ended) is stopped


@pytest.mark.parametrize("digest, warnings", [(ollama.TESTED_DIGEST, 0), ("0" * 64, 1)])
def test_another_answer_model_gives_one_warning_and_no_block(paths, serve, monkeypatch, caplog, digest, warnings):
    monkeypatch.setattr(ollama, "DEFAULT_HOST", serve(Answers(ollama.VERSION, ollama.ANSWER_MODEL, digest=digest)))
    monkeypatch.setattr(ollama.OllamaRuntime, "installed", lambda self: True)
    monkeypatch.setattr(downloads, "repository_ready", lambda *_: True)
    assert downloads.missing(paths, ollama.OllamaRuntime(paths)) == []
    assert len([r for r in caplog.records if "not the tested one" in r.getMessage()]) == warnings
