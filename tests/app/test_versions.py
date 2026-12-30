import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from test_downloads import serve

from audioqa.app import downloads, models, ollama
from audioqa.app.errors import JobError
from audioqa.app.index import EMBEDDER
from audioqa.asr import resolve_model_path
from audioqa.retrieval.embed import HFEmbedder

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


def test_quit_releases_the_answer_model_of_the_users_server(paths, monkeypatch):
    calls = []
    monkeypatch.setattr(ollama, "DEFAULT_HOST", "http://user")
    monkeypatch.setattr(ollama, "usable", lambda host: host == "http://user")
    monkeypatch.setattr(ollama, "responds", lambda host: host == "http://user")
    monkeypatch.setattr(ollama, "has_model", lambda host, *_: host == "http://user")
    monkeypatch.setattr(ollama, "request", lambda host, path, body=None, timeout=10: calls.append((host, path, body, timeout)))
    runtime = ollama.OllamaRuntime(paths)
    runtime.release()
    assert runtime.find() == "http://user"
    runtime.release()
    assert runtime.ensure_running() == "http://user"
    runtime.release()
    assert calls == []
    assert runtime.for_answers() == "http://user"
    runtime.release()
    runtime.release()
    (host, path, body, timeout), = calls
    assert (host, path, body) == ("http://user", "/api/generate", {"model": ollama.ANSWER_MODEL, "keep_alive": 0}) and timeout <= 5


def test_quit_works_when_the_users_server_is_gone(paths, serve, monkeypatch):
    monkeypatch.setattr(ollama, "DEFAULT_HOST", serve(Answers(ollama.VERSION, ollama.ANSWER_MODEL)))
    runtime = ollama.OllamaRuntime(paths)
    assert runtime.for_answers() == ollama.DEFAULT_HOST

    def gone(*_, **__):
        raise ConnectionRefusedError

    monkeypatch.setattr(ollama, "request", gone)
    runtime.release()


def test_the_server_of_the_app_is_only_stopped(paths, serve, monkeypatch):
    runtime = own_copy(paths)
    starts(monkeypatch, serve)
    assert runtime.for_answers() == ollama.PRIVATE_HOST
    monkeypatch.setattr(ollama, "request", lambda *_, **__: pytest.fail("no request"))
    runtime.release()


@pytest.mark.parametrize("digest, warnings", [(ollama.TESTED_DIGEST, 0), ("0" * 64, 1)])
def test_another_answer_model_gives_one_warning_and_no_block(paths, serve, monkeypatch, caplog, digest, warnings):
    monkeypatch.setattr(ollama, "DEFAULT_HOST", serve(Answers(ollama.VERSION, ollama.ANSWER_MODEL, digest=digest)))
    monkeypatch.setattr(ollama.OllamaRuntime, "installed", lambda self: True)
    monkeypatch.setattr(downloads, "repository_ready", lambda *_: True)
    assert downloads.missing(paths, ollama.OllamaRuntime(paths)) == []
    assert len([r for r in caplog.records if "not the tested one" in r.getMessage()]) == warnings


PINNED = {
    "speech": ("CohereLabs/cohere-transcribe-2.0", "e7a14c47621a0b2f905fe22e42f601ac0e218201"),
    "speakers": ("nvidia/Nemotron-3-Diarization", "52a432672732425e4c19765b9fec9b5810e6f4ba"),
    "search": ("microsoft/harrier-oss-v1-0.6b", "f9b9dc8d367d443f2479d27aa5d8d2850c0774ee"),
    "ranking": ("Qwen/Qwen3-Reranker-0.6B", "e61197ed45024b0ed8a2d74b80b4d909f1255473"),
}


def snapshot(cache, key, commit=None):
    repo, pinned = PINNED[key]
    folder = cache / f"models--{repo.replace('/', '--')}" / "snapshots" / (commit or pinned)
    folder.mkdir(parents=True)
    for name in ("config.json", "processor_config.json", "tokenizer.json", "tokenizer_config.json", "model.safetensors"):
        (folder / name).write_text("{}")
    return folder


@pytest.fixture
def cache(tmp_path, monkeypatch):
    monkeypatch.setattr("huggingface_hub.constants.HF_HUB_CACHE", str(tmp_path / "hub"))
    return tmp_path / "hub"


@pytest.mark.parametrize("key", PINNED)
def test_only_the_pinned_revision_is_ready(paths, cache, key):
    other = "b" * 40
    snapshot(cache, key, other)
    refs = cache / f"models--{PINNED[key][0].replace('/', '--')}" / "refs"
    refs.mkdir()
    (refs / "main").write_text(other)
    assert not downloads.repository_ready(paths, key)
    snapshot(cache, key)
    assert downloads.repository_ready(paths, key)


@pytest.mark.parametrize("key", ["speech", "speakers"])
def test_speech_models_load_the_pinned_revision_offline(cache, key):
    snapshot(cache, key, "b" * 40)
    folder = snapshot(cache, key)
    assert Path(resolve_model_path(PINNED[key][0], offline=True)) == folder


@pytest.mark.parametrize("key", PINNED)
def test_size_and_download_ask_for_the_pinned_revision(paths, cache, monkeypatch, key):
    repo, commit = PINNED[key]
    asked = []

    def model_info(self, name, revision=None, **_):
        asked.append((name, revision))
        return SimpleNamespace(siblings=[])

    monkeypatch.setattr("huggingface_hub.HfApi.model_info", model_info)
    monkeypatch.setattr("huggingface_hub.snapshot_download", lambda name, revision=None, **_: asked.append((name, revision)))
    downloads.fetch_repository(paths, repo, lambda *_: None)
    assert asked == [(repo, commit), (repo, commit)]


def test_search_and_ranking_load_the_pinned_revision(monkeypatch):
    loaded = []

    def from_pretrained(name, revision=None, local_files_only=False, **_):
        loaded.append((name, revision, local_files_only))
        return MagicMock()

    loader = SimpleNamespace(from_pretrained=from_pretrained)
    transformers = SimpleNamespace(AutoModel=loader, AutoModelForCausalLM=loader, AutoTokenizer=loader)
    for name, module in (("torch", MagicMock()), ("transformers", transformers), ("accelerate", MagicMock())):
        monkeypatch.setitem(sys.modules, name, module)
    models.QuestionEmbedder(lambda: None)
    models.StreamedReranker(lambda: None)
    HFEmbedder(EMBEDDER, revision=models.REVISIONS[EMBEDDER.hf_id])
    index = SimpleNamespace(replace_recording=lambda *_: None)
    monkeypatch.setattr(HFEmbedder, "encode_documents", lambda self, *_: [])
    monkeypatch.setattr(HFEmbedder, "unload", lambda self: None)
    transcript = SimpleNamespace(segments=[], recording_id="r", name="n", duration_s=1.0)
    models.ModelHost._add_to_index(SimpleNamespace(index=index), transcript)
    search, ranking = PINNED["search"], PINNED["ranking"]
    assert loaded == [(*search, True)] * 2 + [(*ranking, True)] * 2 + [(*search, True)] * 4
