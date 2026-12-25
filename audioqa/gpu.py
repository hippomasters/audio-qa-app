"""GPU helpers: NVML memory monitor and cache release."""

from __future__ import annotations

import ctypes
import gc
import threading


class _Memory(ctypes.Structure):
    _fields_ = [("total", ctypes.c_ulonglong), ("free", ctypes.c_ulonglong), ("used", ctypes.c_ulonglong)]


class VramMonitor:
    """Peak total GPU memory in use (MiB, NVML, whole device), sampled every ``interval`` seconds.

    The number includes the CUDA context and other processes (for example the desktop);
    it is not memory used by one model only. Use as a context manager; read ``.peak_mib``.
    If NVML is not available, ``.peak_mib`` stays ``None``.
    """

    def __init__(self, device_index: int = 0, interval: float = 0.02):
        self.interval = interval
        self.peak_mib: float | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._lib = None
        self._handle = ctypes.c_void_p()
        try:
            lib = ctypes.CDLL("libnvidia-ml.so.1")
            if lib.nvmlInit_v2() == 0 and lib.nvmlDeviceGetHandleByIndex_v2(device_index, ctypes.byref(self._handle)) == 0:
                self._lib = lib
        except OSError:
            self._lib = None

    def read_mib(self) -> float | None:
        if self._lib is None:
            return None
        m = _Memory()
        if self._lib.nvmlDeviceGetMemoryInfo(self._handle, ctypes.byref(m)) != 0:
            return None
        return m.used / 2**20

    def _loop(self) -> None:
        while not self._stop.wait(self.interval):
            v = self.read_mib()
            if v is not None and (self.peak_mib is None or v > self.peak_mib):
                self.peak_mib = v

    def __enter__(self) -> "VramMonitor":
        self.peak_mib = self.read_mib()
        if self._lib is not None:
            self._thread = threading.Thread(target=self._loop, daemon=True)
            self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        if self._thread is not None:
            self._stop.set()
            self._thread.join()
        v = self.read_mib()
        if v is not None and (self.peak_mib is None or v > self.peak_mib):
            self.peak_mib = v
        if self._lib is not None:
            self._lib.nvmlShutdown()


class SmallestStepFull(RuntimeError):
    """The GPU is out of memory and the work is already cut into the smallest steps. A retry of the whole job can not help."""


def is_out_of_memory(exc: BaseException) -> bool:
    return isinstance(exc, RuntimeError) and "out of memory" in str(exc).lower()


def sync_cuda() -> None:
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.synchronize()
    except Exception:
        pass


def free_gpu() -> None:
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass
