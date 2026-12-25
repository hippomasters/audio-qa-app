import http.server
import json
import os
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

import pytest

from audioqa.app import downloads, ollama
from audioqa.app.errors import JobError

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def serve():
    servers = []

    def start(answers):
        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass

            def do_GET(self):
                self.reply()

            def do_POST(self):
                self.rfile.read(int(self.headers["Content-Length"]))
                self.reply()

            def reply(self):
                data = answers[self.path]
                self.send_response(200)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        servers.append(server)
        return f"http://127.0.0.1:{server.server_port}"

    yield start
    for server in servers:
        server.shutdown()


def fake_ollama(*names):
    models = {"models": [{"name": n} for n in names]}
    return {"/api/version": json.dumps({"version": ollama.VERSION}).encode(), "/api/tags": json.dumps(models).encode()}


def test_a_second_ollama_without_the_model_does_not_block_the_library(paths, serve, monkeypatch):
    monkeypatch.setattr(downloads, "repository_ready", lambda *_: True)
    monkeypatch.setattr(ollama, "PRIVATE_HOST", serve(fake_ollama(ollama.ANSWER_MODEL)))
    monkeypatch.setattr(ollama, "DEFAULT_HOST", serve(fake_ollama("llama3:8b")))
    assert downloads.missing(paths, ollama.OllamaRuntime(paths)) == []


def test_a_download_without_a_network_says_so(paths):
    code = ("import sys; from pathlib import Path; from audioqa.app import downloads; from audioqa.app.errors import JobError\n"
            "from audioqa.app.paths import Paths\n"
            "try: downloads.fetch_repository(Paths(Path(sys.argv[1])), 'microsoft/harrier-oss-v1-0.6b', lambda *_: None)\n"
            "except JobError as e: print('JobError', e)\n"
            "except Exception as e: print(type(e).__name__, e)\n")
    with tempfile.TemporaryDirectory() as empty:
        env = {**os.environ, "HF_ENDPOINT": "http://127.0.0.1:9", "HF_HOME": empty, "PYTHONPATH": str(ROOT)}
        out = subprocess.run([sys.executable, "-c", code, str(paths.root)], env=env, capture_output=True, text=True, timeout=200).stdout
    assert out.startswith("JobError") and "internet" in out, out


def test_an_answer_model_download_that_ends_early_is_an_error(serve):
    host = serve({"/api/pull": b'{"status":"pulling","digest":"a","total":1000,"completed":300}\n'})
    with pytest.raises(JobError):
        downloads.fetch_answer_model(host, 1000, lambda *_: None)


def test_a_model_without_tokenizer_files_is_not_complete(tmp_path):
    (tmp_path / "config.json").write_text("{}")
    (tmp_path / "model.safetensors").touch()
    assert not downloads._snapshot_complete(tmp_path)


def test_own_copy_starts_when_the_other_server_has_no_model(paths, serve, monkeypatch):
    runtime = ollama.OllamaRuntime(paths)
    runtime.managed_program.parent.mkdir(parents=True)
    runtime.managed_program.touch()
    monkeypatch.setattr(ollama, "DEFAULT_HOST", serve(fake_ollama("llama3:8b")))
    started = []

    class Process:
        pid = 1

        def __init__(self, command, **_):
            started.append(command[0])
            monkeypatch.setattr(ollama, "PRIVATE_HOST", serve(fake_ollama(ollama.ANSWER_MODEL)))

    monkeypatch.setattr(ollama, "PRIVATE_HOST", "http://127.0.0.1:9")
    monkeypatch.setattr(ollama.subprocess, "Popen", Process)
    host = runtime.ensure_running()
    assert started == [str(runtime.managed_program)] and host == ollama.PRIVATE_HOST
    assert runtime.ensure_running() == host and len(started) == 1


def test_answer_model_download_that_finishes(serve):
    host = serve({"/api/pull": b'{"status":"pulling","digest":"a","total":1000,"completed":1000}\n{"status":"success"}\n'})
    downloads.fetch_answer_model(host, 1000, lambda *_: None)
