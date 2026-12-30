from __future__ import annotations

import json
import logging
import os
import platform
import re
import shutil
import subprocess
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import psutil

from .errors import JobError
from .gpu_check import NO_WINDOW
from .paths import Paths

log = logging.getLogger(__name__)
DEFAULT_HOST = "http://127.0.0.1:11434"
PRIVATE_PORT = 47822
RELEASE_TIMEOUT_S = 5
PRIVATE_ADDRESS = f"127.0.0.1:{PRIVATE_PORT}"
PRIVATE_HOST = f"http://{PRIVATE_ADDRESS}"
ANSWER_MODEL = "qwen3.5:9b"
CONTEXT_TOKENS = 8192
VERSION = "0.40.25"
MIN_VERSION = "0.40.11"
TESTED_DIGEST = "56671c2ab9385f9cfcb404638e32cd62d88e3501d44822208363c010179a3c90"


@dataclass(frozen=True)
class Download:
    url: str
    sha256: str
    size: int


_RELEASE = f"https://github.com/ollama/ollama/releases/download/v{VERSION}/"
DOWNLOADS = {
    ("Linux", "x86_64"): Download(_RELEASE + "ollama-linux-amd64.tar.zst",
                                  "48dae470e2cf4a5d42d36dcf8a9364facef4bd277bf2a7a5e7518a9991d4ef99", 1_757_000_000),
    ("Windows", "AMD64"): Download(_RELEASE + "ollama-windows-amd64.zip",
                                   "200af8fb0c11526e1f35fff6302edd18908e571da77d30a228eeed49a73b0ec1", 1_809_000_000),
}


def download_for_this_computer() -> Download | None:
    return DOWNLOADS.get((platform.system(), platform.machine()))


def request(host: str, path: str, body: dict | None = None, timeout: float = 10) -> dict:
    data = json.dumps(body).encode() if body is not None else None
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(urllib.request.Request(host + path, data=data, headers={"Content-Type": "application/json"}), timeout=timeout) as r:
        return json.loads(r.read() or b"{}")


def recent(version: str | None) -> bool:
    found = re.match(r"(\d+)\.(\d+)\.(\d+)(-rc)?", version or "")
    if not found:
        return False
    *numbers, candidate = found.groups()
    return (*map(int, numbers), not candidate) >= (*map(int, MIN_VERSION.split(".")), True)


def server_version(host: str) -> str | None:
    try:
        return str(request(host, "/api/version", timeout=2)["version"])
    except (OSError, ValueError, KeyError, TypeError):
        return None


def program_version(program: str) -> str | None:
    try:
        result = subprocess.run([program, "--version"], env={**os.environ, "OLLAMA_HOST": "127.0.0.1:9"}, stdin=subprocess.DEVNULL,
                                capture_output=True, text=True, errors="replace", timeout=10, **NO_WINDOW)
    except (OSError, subprocess.SubprocessError):
        return None
    output = result.stdout + result.stderr
    found = re.search(r"client version is (\S+)", output) or re.search(r"version is (\S+)", output)
    return found[1] if found else None


def responds(host: str) -> bool:
    return server_version(host) is not None


def usable(host: str) -> bool:
    return recent(server_version(host))


def installed_models(host: str) -> dict[str, str | None]:
    return {m["name"]: m.get("digest") for m in request(host, "/api/tags")["models"]}


def has_model(host: str, model: str = ANSWER_MODEL) -> bool:
    try:
        return model in installed_models(host)
    except (OSError, ValueError, KeyError):
        return False


def warn_if_untested(host: str) -> None:
    try:
        digest = installed_models(host)[ANSWER_MODEL]
    except (OSError, ValueError, KeyError):
        return
    if digest != TESTED_DIGEST:
        log.warning("the installed answer model %s is not the tested one (digest %s, tested %s)", ANSWER_MODEL, digest, TESTED_DIGEST)


def load_model(host: str) -> None:
    try:
        request(host, "/api/generate", {"model": ANSWER_MODEL, "keep_alive": "30m", "options": {"num_ctx": CONTEXT_TOKENS}}, timeout=300)
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode(errors="replace")[:300]
        raise JobError(f"The answer model could not start. Ollama says: {detail}") from exc
    except OSError as exc:
        raise JobError("The answer model did not respond. Try again.") from exc


def unload_models(host: str) -> None:
    try:
        loaded = [m["name"] for m in request(host, "/api/ps")["models"]]
        for name in loaded:
            request(host, "/api/generate", {"model": name, "keep_alive": 0}, timeout=60)
        deadline = time.monotonic() + 30
        while loaded and request(host, "/api/ps")["models"] and time.monotonic() < deadline:
            time.sleep(0.1)
    except (OSError, ValueError, KeyError):
        return


class OllamaRuntime:
    def __init__(self, paths: Paths):
        self.paths = paths
        self._pid_file = paths.state / "ollama.pid"
        self._borrowed: str | None = None

    @property
    def managed_program(self) -> Path:
        name = Path("ollama.exe") if os.name == "nt" else Path("bin/ollama")
        return self.paths.ollama / VERSION / name

    def program(self) -> str | None:
        if self.managed_program.is_file():
            return str(self.managed_program)
        found = shutil.which("ollama")
        return found if found and recent(program_version(found)) else None

    def installed(self) -> bool:
        return self.program() is not None or self.find() is not None

    def find(self) -> str | None:
        running = [h for h in (DEFAULT_HOST, PRIVATE_HOST) if usable(h)]
        return next((h for h in running if has_model(h)), running[0] if running else None)

    def ensure_running(self) -> str:
        if responds(PRIVATE_HOST) and not usable(PRIVATE_HOST):
            self.stop()
        host = self.find()
        own_copy_can_help = self.managed_program.is_file() and not responds(PRIVATE_HOST)
        if host and (has_model(host) or not own_copy_can_help):
            return host
        program = self.program()
        if not program:
            raise JobError("The program that runs the answer model is missing. Open Audio Q&A setup to download it.")
        if responds(PRIVATE_HOST) and not usable(PRIVATE_HOST):
            raise JobError("Another program uses the network port of the answer engine. Restart the computer and try again.")
        env = {**os.environ, "OLLAMA_HOST": PRIVATE_ADDRESS, "OLLAMA_MAX_LOADED_MODELS": "1", "OLLAMA_NUM_PARALLEL": "1",
               "LLAMA_ARG_CACHE_RAM": "0"}
        if program == str(self.managed_program):
            env["OLLAMA_MODELS"] = str(self.paths.ollama / "models")
        flags = NO_WINDOW or {"start_new_session": True}
        with open(self.paths.logs / "ollama.log", "ab") as log:
            process = subprocess.Popen([program, "serve"], env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=log, **flags)
        self._pid_file.write_text(str(process.pid))
        deadline = time.monotonic() + 60
        while time.monotonic() < deadline:
            if usable(PRIVATE_HOST):
                return PRIVATE_HOST
            if process.poll() is not None:
                break
            time.sleep(0.2)
        self.stop()
        raise JobError(f"The answer model could not start. Details are in {self.paths.logs / 'ollama.log'}")

    def for_answers(self) -> str:
        host = self.ensure_running()
        self._borrowed = host if host == DEFAULT_HOST else None
        return host

    def release(self) -> None:
        host, self._borrowed = self._borrowed, None
        if host is None:
            return
        try:
            request(host, "/api/generate", {"model": ANSWER_MODEL, "keep_alive": 0}, timeout=RELEASE_TIMEOUT_S)
        except (OSError, ValueError):
            log.warning("the answer model stays on the graphics card until Ollama removes it")

    def stop(self) -> None:
        try:
            process = psutil.Process(int(self._pid_file.read_text()))
            if "ollama" in process.name().lower() and process.environ().get("OLLAMA_HOST") == PRIVATE_ADDRESS:
                stop_process_tree(process)
        except (OSError, ValueError, psutil.Error):
            pass
        self._pid_file.unlink(missing_ok=True)


def stop_process_tree(process: psutil.Process, grace_s: float = 5) -> None:
    try:
        family = [*process.children(recursive=True), process]
    except psutil.NoSuchProcess:
        return
    for p in family:
        try:
            p.terminate()
        except psutil.NoSuchProcess:
            pass
    _, alive = psutil.wait_procs(family, timeout=grace_s)
    for p in alive:
        try:
            p.kill()
        except psutil.NoSuchProcess:
            pass
    psutil.wait_procs(alive, timeout=grace_s)
