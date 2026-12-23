from __future__ import annotations

import json
import logging
import os
import signal
import socket
import sqlite3
import subprocess
import sys
import threading
import time
import uuid

import filelock
import psutil

from .errors import StartError, library_message
from .ollama import request
from .paths import Paths

log = logging.getLogger(__name__)
PORT = 47821
START_TIMEOUT_S = 60
STOP_TIMEOUT_S = 60
EXPLAINED = 3


def _address_file(paths: Paths):
    return paths.state / "server.json"


def running_url(paths: Paths) -> str | None:
    try:
        address = json.loads(_address_file(paths).read_text())
        health = request(address["url"], "/api/health", timeout=3)
    except (OSError, ValueError, KeyError):
        return None
    return address["url"] if health.get("instance") == address["instance"] else None


def _listen() -> socket.socket:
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
    try:
        _serve(paths)
    except (OSError, sqlite3.Error) as exc:
        raise StartError(library_message(exc, paths.root)) from exc


def _serve(paths: Paths) -> None:
    import uvicorn

    from .database import Database
    from .engine import Engine
    from .events import EventBus
    from .logs import configure
    from .server import create_app
    from .tray import start as start_tray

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

            def quit_from_tray() -> None:
                engine.bus.close()
                quit_()

            app = create_app(engine, port, instance, quit_)
            server = uvicorn.Server(uvicorn.Config(app, log_config=None, access_log=False, timeout_graceful_shutdown=3))
            _address_file(paths).write_text(json.dumps({"url": f"http://127.0.0.1:{port}", "instance": instance, "pid": os.getpid()}))
            log.info("listening on port %d", port)
            stop_tray = start_tray(paths, f"http://127.0.0.1:{port}", quit_from_tray)
            try:
                server.run(sockets=[listener])
            finally:
                stop_tray()
        except Exception:
            log.exception("the server stopped with an error")
            raise
        finally:
            _address_file(paths).unlink(missing_ok=True)
            listener.close()


def start_in_background(paths: Paths) -> str:
    url = running_url(paths)
    if url:
        return url
    try:
        paths.create()
        output = open(paths.logs / "start.log", "wb")
    except OSError as exc:
        raise StartError(library_message(exc, paths.root)) from exc
    if os.name == "nt":
        flags = {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW}
    else:
        flags = {"start_new_session": True}
    with output:
        process = subprocess.Popen([sys.executable, "-m", "audioqa.app", "serve"], stdin=subprocess.DEVNULL, stdout=output,
                                   stderr=output, cwd=paths.root, **flags)
    threading.Thread(target=process.wait, daemon=True).start()
    deadline = time.monotonic() + START_TIMEOUT_S
    while time.monotonic() < deadline:
        if url := running_url(paths):
            return url
        if process.poll() not in (None, 0):
            time.sleep(1)
            if url := running_url(paths):
                return url
            break
        time.sleep(0.2)
    if process.poll() == EXPLAINED:
        raise StartError((paths.logs / "start.log").read_text(encoding="utf-8", errors="replace").strip())
    raise StartError(f"Audio Q&A could not start. Details are in {paths.logs}")


def stop(paths: Paths) -> bool:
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
    if hasattr(signal, "SIGHUP"):
        signal.signal(signal.SIGHUP, signal.SIG_IGN)
