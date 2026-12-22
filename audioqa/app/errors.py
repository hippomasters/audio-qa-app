import errno
import shutil
import sqlite3
from pathlib import Path

FULL_BYTES = 2**20


class StartError(RuntimeError):
    pass


class JobError(Exception):
    pass


UNEXPECTED = "Something went wrong in Audio Q&A. Try again. If it happens again, the log file has the details."
DISK_FULL = "The disk is full. Free some disk space and try again."
GPU_FULL = "The graphics card ran out of memory. Close other programs that use it (games, video editors) and try again."


def no_space(folder: Path) -> bool:
    try:
        return shutil.disk_usage(folder).free < FULL_BYTES
    except OSError:
        return False


def is_disk_full(exc: BaseException, folder: Path) -> bool:
    if getattr(exc, "errno", None) == errno.ENOSPC or "disk is full" in str(exc):
        return True
    return isinstance(exc, OSError | sqlite3.Error) and no_space(folder)


def job_message(exc: BaseException, folder: Path) -> str:
    return DISK_FULL if is_disk_full(exc, folder) else UNEXPECTED


def library_message(exc: BaseException, folder: Path) -> str:
    if is_disk_full(exc, folder):
        return "The disk is full. Free some disk space and open Audio Q&A again."
    return f"Audio Q&A cannot use its library in {folder}. The system says: {exc}"
