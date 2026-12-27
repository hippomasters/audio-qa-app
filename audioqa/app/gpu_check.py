from __future__ import annotations

import os
import shutil
import subprocess
from dataclasses import asdict, dataclass

MIN_MEMORY_MIB = 7600
MIN_DRIVER = 580
NO_WINDOW = {"creationflags": subprocess.CREATE_NO_WINDOW} if os.name == "nt" else {}


@dataclass(frozen=True)
class Gpu:
    uuid: str
    name: str
    memory_mib: int
    driver: str


@dataclass(frozen=True)
class GpuStatus:
    supported: bool
    name: str | None
    memory_mib: int | None
    message: str | None

    def to_dict(self) -> dict:
        return asdict(self)


def list_gpus() -> list[Gpu]:
    exe = shutil.which("nvidia-smi")
    if not exe:
        return []
    try:
        out = subprocess.run([exe, "--query-gpu=uuid,name,memory.total,driver_version", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=20, check=True, **NO_WINDOW).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    gpus = []
    for line in out.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) == 4 and parts[2].isdigit():
            gpus.append(Gpu(parts[0], parts[1], int(parts[2]), parts[3]))
    return gpus


def best_gpu(gpus: list[Gpu] | None = None) -> Gpu | None:
    return max(list_gpus() if gpus is None else gpus, key=lambda g: g.memory_mib, default=None)


def check(gpus: list[Gpu] | None = None) -> GpuStatus:
    gpu = best_gpu(gpus)
    if gpu is None:
        return GpuStatus(False, None, None, "Audio Q&A needs an NVIDIA graphics card with 8 GB of memory and a working NVIDIA driver. "
                                            "None was found on this computer.")
    if gpu.memory_mib < MIN_MEMORY_MIB:
        return GpuStatus(False, gpu.name, gpu.memory_mib,
                         f"Audio Q&A needs a graphics card with 8 GB of memory. The {gpu.name} has {gpu.memory_mib / 1024:.0f} GB.")
    major = gpu.driver.split(".")[0]
    if major.isdigit() and int(major) < MIN_DRIVER:
        return GpuStatus(False, gpu.name, gpu.memory_mib,
                         f"Audio Q&A needs version {MIN_DRIVER} or newer of the NVIDIA driver. This computer has version {gpu.driver}. "
                         "Update the driver, then restart the computer.")
    return GpuStatus(True, gpu.name, gpu.memory_mib, None)
