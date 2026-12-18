import shutil
import struct
import sys
import wave
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))

from audioqa.config import Settings  # noqa: E402

needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")


def write_tone_wav(path: Path, seconds: float = 1.0, rate: int = 44100, channels: int = 2) -> Path:
    """A quiet 440 Hz tone: input in a format that ingest must convert."""
    import math

    n = int(seconds * rate)
    frames = b"".join(
        struct.pack("<" + "h" * channels, *([int(8000 * math.sin(2 * math.pi * 440 * i / rate))] * channels))
        for i in range(n)
    )
    with wave.open(str(path), "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(frames)
    return path


@pytest.fixture
def settings(tmp_path):
    return Settings(cache_dir=tmp_path / "cache", max_upload_mb=1, max_duration_s=30.0)
