"""Start, find and stop the one running copy of the application."""

from __future__ import annotations

import json
import logging
import os
import signal
import socket
import subprocess
import sys
import threading
import time
import uuid

import filelock
import psutil

from .ollama import request
from .paths import Paths

log = logging.getLogger(__name__)
PORT = 47821
START_TIMEOUT_S = 60
STOP_TIMEOUT_S = 60


class StartError(RuntimeError):
    pass


def _address_file(paths: Paths):
    return paths.state / "server.json"


def running_url(paths: Paths) -> str | None:
    """Address of the running application, or None."""
    try:
        address = json.loads(_address_file(paths).read_text())
        health = request(address["url"], "/api/health", timeout=3)
    except (OSError, ValueError, KeyError):
        return None
    return address["url"] if health.get("instance") == address["instance"] else None


def _listen() -> socket.socket:
    """The usual port, or a free one if another program uses it."""
    for port in (PORT, 0):
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        if os.name == "posix":
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        else:
            s.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        try:
            s.bind(("127.0.0.1", port))
            return s
        except OSError:
            s.close()
    raise StartError("Audio Q&A could not open a network port on this computer.")


def serve(paths: Paths) -> None:
    """Run the application in this process until it is stopped."""
    import uvicorn

    from .database import Database
    from .engine import Engine
    from .events import EventBus
    from .logs import configure
    from .server import create_app

    paths.create()
    configure(paths.logs / "server.log")
    lock = filelock.FileLock(paths.state / "server.lock")
    try:
        lock.acquire(timeout=0)
    except filelock.Timeout as exc:
        raise StartError("Audio Q&A already runs.") from exc
    with lock:
        listener = _listen()
        port = listener.getsockname()[1]
        instance = uuid.uuid4().hex
        try:
            engine = Engine(paths, Database(paths.database), EventBus())

            def quit_() -> None:
                server.should_exit = True

            app = create_app(engine, port, instance, quit_)
            server = uvicorn.Server(uvicorn.Config(app, log_config=None, access_log=False, timeout_graceful_shutdown=3))
            _address_file(paths).write_text(json.dumps({"url": f"http://127.0.0.1:{port}", "instance": instance, "pid": os.getpid()}))
            log.info("listening on port %d", port)
            server.run(sockets=[listener])
        except Exception:
            log.exception("the server stopped with an error")
            raise
        finally:
            _address_file(paths).unlink(missing_ok=True)
            listener.close()


def start_in_background(paths: Paths) -> str:
    """Start the application if it does not run. Returns its address."""
    url = running_url(paths)
    if url:
        return url
    paths.create()
    if os.name == "nt":
        flags = {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW}
    else:
        flags = {"start_new_session": True}
    with open(paths.logs / "start.log", "wb") as output:
        process = subprocess.Popen([sys.executable, "-m", "audioqa.app", "serve"], stdin=subprocess.DEVNULL, stdout=output,
                                   stderr=output, cwd=paths.root, **flags)
    threading.Thread(target=process.wait, daemon=True).start()
    deadline = time.monotonic() + START_TIMEOUT_S
    while time.monotonic() < deadline:
        if url := running_url(paths):
            return url
        if process.poll() not in (None, 0):
            time.sleep(1)  # another copy can have started at the same moment
            if url := running_url(paths):
                return url
            break
        time.sleep(0.2)
    raise StartError(f"Audio Q&A could not start. Details are in {paths.logs}")


def stop(paths: Paths) -> bool:
    """Stop the running application and wait until its process ends. Returns False when it did not run."""
    url = running_url(paths)
    if url is None:
        return False
    processes = _server_processes(json.loads(_address_file(paths).read_text())["pid"])
    request(url, "/api/quit", {})
    _, alive = psutil.wait_procs(processes, timeout=STOP_TIMEOUT_S)
    if alive:
        raise StartError("Audio Q&A did not stop.")
    return True


def _server_processes(pid: int) -> list[psutil.Process]:
    """The server, and on Windows also the small Python launcher that started it: it keeps the start log open."""
    try:
        server = psutil.Process(pid)
        parent = server.parent()
        if parent and "audioqa.app" in parent.cmdline():
            return [server, parent]
        return [server]
    except psutil.NoSuchProcess:
        return []
    except psutil.AccessDenied:
        return [server]


def ignore_hangup() -> None:
    """Keep the server alive when the terminal that started it closes."""
    if hasattr(signal, "SIGHUP"):
        signal.signal(signal.SIGHUP, signal.SIG_IGN)
