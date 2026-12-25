import os
import subprocess
import sys
from pathlib import Path

import pytest
from huggingface_hub import constants

from audioqa.app import autostart, cli, downloads, service, shortcut

ROOT = Path(__file__).resolve().parents[2]
RM = "ollama rm qwen3.5:9b"


@pytest.fixture
def computer(paths, tmp_path, monkeypatch):
    cache = tmp_path / "hub"
    monkeypatch.setenv("AUDIOQA_HOME", str(paths.root))
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("USERPROFILE", str(tmp_path / "home"))
    monkeypatch.delenv("OLLAMA_MODELS", raising=False)
    monkeypatch.setattr(constants, "HF_HUB_CACHE", str(cache))
    monkeypatch.setattr(cli, "SYSTEM_OLLAMA_MODELS", (), raising=False)
    monkeypatch.setattr(cli.shutil, "which", lambda name: None)
    monkeypatch.setattr(service, "stop", lambda paths: False)
    monkeypatch.setattr(shortcut, "remove", lambda: None)
    monkeypatch.setattr(autostart, "disable", lambda: None)
    return cache


def folder_of(cache, key):
    return cache / f"models--{downloads.repositories()[key].replace('/', '--')}"


def fill(folder, size):
    (folder / "blobs").mkdir(parents=True)
    (folder / "blobs" / "weights").write_bytes(b"0" * size)


def uninstall(capsys, *options):
    with pytest.raises(SystemExit) as done:
        cli.main(["uninstall", *options])
    assert done.value.code == 0
    return capsys.readouterr().out


def add_ollama_model(store):
    manifest = store / "manifests" / "registry.ollama.ai" / "library" / "qwen3.5" / "9b"
    manifest.parent.mkdir(parents=True)
    manifest.write_text("{}")


def test_lists_only_the_models_of_the_app_that_are_there(computer, capsys):
    fill(folder_of(computer, "speech"), 200_000_000)
    fill(folder_of(computer, "search"), 1000)
    fill(computer / "models--other--model", 1000)
    out = uninstall(capsys)
    assert f"{folder_of(computer, 'speech')} (0.2 GB)" in out and str(folder_of(computer, "search")) in out
    assert str(folder_of(computer, "speakers")) not in out and "other--model" not in out
    assert "uv tool uninstall audio-qa" in out and RM not in out
    assert folder_of(computer, "speech").is_dir()


def test_missing_folders(computer, paths, capsys):
    out = uninstall(capsys, "--delete-library")
    assert "downloaded models" not in out and "uv tool uninstall audio-qa" in out
    assert "still in" not in uninstall(capsys)
    assert not paths.root.exists()


@pytest.mark.skipif(os.name != "posix" or os.geteuid() == 0, reason="needs file permissions that apply")
def test_folder_that_cannot_be_read(computer, capsys):
    folder = folder_of(computer, "speech")
    fill(folder, 1000)
    folder.chmod(0)
    try:
        assert f"{folder} (size unknown)" in uninstall(capsys)
        computer.chmod(0)
        assert str(folder) in uninstall(capsys)
    finally:
        computer.chmod(0o700)
        folder.chmod(0o700)


def test_unreadable_folder_is_reported_without_a_size(computer, monkeypatch, capsys):
    fill(folder_of(computer, "speech"), 1000)

    def walk(folder, onerror):
        onerror(PermissionError(13, "denied"))
        return []

    monkeypatch.setattr(cli.os, "walk", walk)
    assert f"{folder_of(computer, 'speech')} (size unknown)" in uninstall(capsys)


def test_answer_engine_in_the_library_is_named(computer, paths, capsys):
    fill(paths.ollama, 100_000_000)
    assert f"{paths.ollama} (0.1 GB)" in uninstall(capsys)
    assert str(paths.ollama) not in uninstall(capsys, "--delete-library")


def test_answer_model_in_the_own_ollama(computer, tmp_path, capsys):
    add_ollama_model(tmp_path / "home" / ".ollama" / "models")
    assert f"Your Ollama has the answer model qwen3.5:9b. To remove it, run: {RM}" in uninstall(capsys)


def test_answer_model_in_a_chosen_ollama_folder(computer, tmp_path, monkeypatch, capsys):
    add_ollama_model(tmp_path / "chosen")
    monkeypatch.setenv("OLLAMA_MODELS", str(tmp_path / "chosen"))
    assert RM in uninstall(capsys)


def test_own_ollama_whose_models_are_not_seen(computer, monkeypatch, capsys):
    monkeypatch.setattr(cli.shutil, "which", lambda name: "/usr/bin/ollama")
    assert "Your own Ollama can have the answer model" in uninstall(capsys)


@pytest.mark.parametrize(("name", "inside"), [("HF_HOME", "hub"), ("HF_HUB_CACHE", ".")])
def test_uses_the_chosen_model_cache(paths, tmp_path, name, inside):
    cache = tmp_path / "chosen" / inside
    fill(folder_of(cache, "ranking"), 1000)
    env = {k: v for k, v in os.environ.items() if k not in ("HF_HOME", "HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE")}
    env.update({name: str(tmp_path / "chosen"), "PYTHONPATH": str(ROOT)})
    code = "from audioqa.app import cli; cli._list_models()"
    out = subprocess.run([sys.executable, "-c", code], env=env, text=True, capture_output=True, check=True).stdout
    assert str(folder_of(cache, "ranking")) in out
