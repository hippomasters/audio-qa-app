"""GPU helpers shared by the model stages (8 GB VRAM budget: one big model at a time)."""

from __future__ import annotations

import gc
import glob
import logging
import os
import sys
from functools import lru_cache

log = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def preload_cuda_libs() -> None:
    """Make pip-installed CUDA libraries (cuBLAS / cuDNN wheels) visible to CTranslate2.

    torch loads them for itself, but CTranslate2 dlopen()s ``libcudnn*.so.9`` by name.
    Loading them once with RTLD_GLOBAL avoids having to export LD_LIBRARY_PATH.
    """
    if not sys.platform.startswith("linux"):
        return
    try:
        import ctypes

        import nvidia  # type: ignore[import-not-found]
    except Exception:
        return
    roots = list(getattr(nvidia, "__path__", []))
    for pattern in ("cublas/lib/libcublas*.so*", "cudnn/lib/libcudnn*.so*"):
        for root in roots:
            for lib in sorted(glob.glob(os.path.join(root, pattern))):
                try:
                    ctypes.CDLL(lib, mode=ctypes.RTLD_GLOBAL)
                except OSError:
                    pass


@lru_cache(maxsize=1)
def has_cuda() -> bool:
    if os.environ.get("AUDIOQA_DEVICE", "").lower() == "cpu":
        return False
    try:
        import torch

        return bool(torch.cuda.is_available())
    except Exception:
        try:
            import ctranslate2

            return ctranslate2.get_cuda_device_count() > 0
        except Exception:
            return False


def torch_device() -> str:
    return "cuda" if has_cuda() else "cpu"


def free_gpu() -> None:
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass
