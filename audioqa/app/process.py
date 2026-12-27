from __future__ import annotations

import multiprocessing
import os
import signal
import time
from collections.abc import Callable, Iterator
from pathlib import Path

import psutil

from .errors import DISK_FULL, JobError, no_space
from .ollama import stop_process_tree

SHUTDOWN_S = 10
CRASHED = "The program that runs the models stopped unexpectedly. Try again."
KILLED = "The system stopped the models, probably because the computer ran out of memory. Close other programs and try again."


class WorkerProcess:
    def __init__(self, target: Callable, root: Path, gpu_uuid: str | None = None):
        self._target, self._root, self._gpu_uuid = target, root, gpu_uuid
        self._process: multiprocessing.process.BaseProcess | None = None
        self._pipe = None

    @property
    def running(self) -> bool:
        return self._process is not None and self._process.is_alive()

    def _start(self) -> None:
        context = multiprocessing.get_context("spawn")
        self._pipe, child = context.Pipe()
        self._process = context.Process(target=self._target, args=(child, str(self._root), self._gpu_uuid), daemon=False)
        self._process.start()
        child.close()

    def run(self, job: dict, cancelled: Callable[[], bool]) -> Iterator[dict]:
        if not self.running:
            self.stop()
            self._start()
        try:
            self._pipe.send(job)
            while True:
                if cancelled():
                    self.stop()
                    return
                if not self._pipe.poll(0.1):
                    if not self.running and not self._pipe.poll():
                        raise EOFError
                    continue
                message = self._pipe.recv()
                if message["type"] == "failed":
                    if message.get("restart"):
                        self.stop()
                    raise JobError(message["message"])
                yield message
                if message["type"] == "done":
                    return
        except (EOFError, OSError) as exc:
            if self._ended_by_shutdown(cancelled):
                self.stop()
                return
            raise JobError(self._reason_of_death()) from exc

    def _ended_by_shutdown(self, cancelled: Callable[[], bool]) -> bool:
        self._process.join(timeout=5)
        if os.name != "posix" or self._process.exitcode != -signal.SIGTERM:
            return False
        deadline = time.monotonic() + SHUTDOWN_S
        while not cancelled():
            if time.monotonic() > deadline:
                return False
            time.sleep(0.05)
        return True

    def _reason_of_death(self) -> str:
        process = self._process
        process.join(timeout=5)
        killed = os.name == "posix" and process.exitcode == -signal.SIGKILL
        self.stop()
        if no_space(self._root):
            return DISK_FULL
        return KILLED if killed else CRASHED

    def reply(self, message: dict) -> None:
        self._pipe.send(message)

    def stop(self) -> None:
        if self._process is not None and self._process.pid is not None:
            try:
                stop_process_tree(psutil.Process(self._process.pid))
            except psutil.NoSuchProcess:
                pass
            self._process.join()
        if self._pipe is not None:
            self._pipe.close()
        self._process = self._pipe = None
