"""Stage 1: validate an upload and normalise it to 16 kHz mono PCM WAV with FFmpeg."""

from __future__ import annotations

import hashlib
import os
import re
import shutil
import subprocess
import unicodedata
import wave
from pathlib import Path

ALLOWED_EXTENSIONS = {
    ".mp3", ".wav", ".flac", ".m4a", ".aac", ".ogg", ".oga", ".opus", ".wma", ".webm",
    ".mp4", ".mkv", ".mov", ".avi", ".m4v", ".mpeg", ".mpg", ".3gp",
}
SAMPLE_RATE = 16_000
_RECORDING_ID = re.compile(r"^[0-9a-f]{16}$")


class IngestError(ValueError):
    """Raised for user-facing problems with an uploaded file."""


def safe_filename(name: str, max_len: int = 120) -> str:
    """Reduce any client-supplied name to a harmless basename.

    Drops directory parts (both separators), control characters, leading dots and
    anything outside ``[A-Za-z0-9._ -]``. Never returns an empty string, ``.`` or ``..``.
    """
    name = unicodedata.normalize("NFKC", name or "")
    name = name.replace("\\", "/").split("/")[-1]
    name = "".join(ch for ch in name if ch.isprintable())
    name = re.sub(r"[^A-Za-z0-9._ -]+", "_", name).strip(" .")
    name = re.sub(r"\.{2,}", ".", name)
    if len(name) > max_len:
        stem, ext = os.path.splitext(name)
        name = stem[: max_len - len(ext)] + ext
    return name or "upload"


def is_recording_id(value: str) -> bool:
    return bool(_RECORDING_ID.match(value or ""))


def check_extension(name: str) -> str:
    ext = os.path.splitext(name)[1].lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise IngestError(f"unsupported file type {ext or '(none)'}")
    return ext


def content_hash(path: str | Path, chunk_size: int = 1 << 20) -> str:
    """First 16 hex chars of SHA-256 of the file content: the recording id."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while block := fh.read(chunk_size):
            h.update(block)
    return h.hexdigest()[:16]


def find_ffmpeg() -> str:
    exe = os.environ.get("AUDIOQA_FFMPEG") or shutil.which("ffmpeg")
    if not exe:
        raise IngestError("ffmpeg not found; install it or set AUDIOQA_FFMPEG")
    return exe


def to_wav(src: str | Path, dst: str | Path, timeout: float = 3600) -> float:
    """Decode ``src`` (any audio/video container) to 16 kHz mono s16 WAV. Returns duration (s)."""
    src = Path(src).resolve()  # absolute path: a name like "-i" can never be parsed as an option
    dst = Path(dst).resolve()
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(".tmp.wav")
    cmd = [
        find_ffmpeg(), "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
        "-i", str(src), "-vn", "-sn", "-dn", "-ac", "1", "-ar", str(SAMPLE_RATE),
        "-c:a", "pcm_s16le", "-f", "wav", str(tmp),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    if proc.returncode != 0 or not tmp.exists():
        tmp.unlink(missing_ok=True)
        err = (proc.stderr or "").strip().splitlines()
        raise IngestError("ffmpeg could not decode the file: " + (err[-1] if err else "no audio stream"))
    duration = wav_duration(tmp)
    if duration <= 0.1:
        tmp.unlink(missing_ok=True)
        raise IngestError("file contains no audible audio")
    os.replace(tmp, dst)
    return duration


def wav_duration(path: str | Path) -> float:
    with wave.open(str(path), "rb") as w:
        return w.getnframes() / float(w.getframerate())


def read_wav(path: str | Path):
    """Return (float32 numpy array in [-1, 1], sample_rate) for a 16-bit PCM WAV."""
    import numpy as np

    with wave.open(str(path), "rb") as w:
        sr = w.getframerate()
        frames = w.readframes(w.getnframes())
        channels = w.getnchannels()
    audio = np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768.0
    if channels > 1:
        audio = audio.reshape(-1, channels).mean(axis=1)
    return audio, sr
