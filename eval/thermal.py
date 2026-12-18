"""CPU temperature guard (Aditya's rule): pause at a CPU package temperature >= 95 C, resume at <= 90 C."""
from __future__ import annotations

import glob
import time
from pathlib import Path

PAUSE_C = 95.0
RESUME_C = 90.0


def cpu_package_c() -> float | None:
    """Package temperature in C from the coretemp hwmon, None when it cannot be read."""
    for d in glob.glob("/sys/class/hwmon/hwmon*"):
        try:
            if (Path(d) / "name").read_text().strip() != "coretemp":
                continue
            for lab in glob.glob(d + "/temp*_label"):
                if Path(lab).read_text().strip().startswith("Package"):
                    return int(Path(lab.replace("_label", "_input")).read_text()) / 1000.0
        except (OSError, ValueError):
            continue
    return None


_paused_total = 0.0


def guard(log=print) -> float:
    """Block while the CPU is at or above PAUSE_C until it falls to RESUME_C. Returns seconds paused in this call."""
    global _paused_total
    t = cpu_package_c()
    if t is None or t < PAUSE_C:
        return 0.0
    t0 = time.time()
    log(f"THERMAL pause at {t:.0f} C")
    while True:
        time.sleep(5)
        t = cpu_package_c()
        if t is None or t <= RESUME_C:
            break
    dt = time.time() - t0
    _paused_total += dt
    log(f"THERMAL resume at {t} C after {dt:.0f} s")
    return dt


def paused_total() -> float:
    return _paused_total
