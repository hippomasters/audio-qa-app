"""Errors with a message that the user can read."""

import errno
import shutil
import sqlite3
from pathlib import Path

FULL_BYTES = 2**20  # with less free space SQLite cannot work


class JobError(Exception):
    """The job failed. The message says what happened and what to do."""


UNEXPECTED = "Something went wrong in Audio Q&A. Try again. If it happens again, the log file has the details."
DISK_FULL = "The disk is full. Free some disk space and try again."
GPU_FULL = "The graphics card ran out of memory. Close other programs that use it (games, video editors) and try again."


def no_space(folder: Path) -> bool:
    try:
        return shutil.disk_usage(folder).free < FULL_BYTES
    except OSError:
        return False


def is_disk_full(exc: BaseException, folder: Path) -> bool:
    """SQLite often reports a full disk as "disk I/O error", so the free space of ``folder`` is checked too."""
    if getattr(exc, "errno", None) == errno.ENOSPC or "disk is full" in str(exc):
        return True
    return isinstance(exc, OSError | sqlite3.Error) and no_space(folder)


def job_message(exc: BaseException, folder: Path) -> str:
    """What the user reads when a job stops because of an error that nobody expected."""
    return DISK_FULL if is_disk_full(exc, folder) else UNEXPECTED
