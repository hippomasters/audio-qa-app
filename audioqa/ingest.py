"""Stage 1 - ingest: validate an input file and decode it to 16 kHz mono with FFmpeg.

Safety rules:
* The client file name is never used as a path. It is reduced to a harmless label.
* The stored file is named by content hash (``<id>.wav``), never by the client name.
* FFmpeg gets an absolute path, so a name like ``-i`` can not be read as an option.
* Size and duration limits apply before and after decoding.
"""

from __future__ import annotations

import hashlib
import os
import re
import shutil
import subprocess
import unicodedata
import wave
from dataclasses import dataclass
from pathlib import Path

from .config import SAMPLE_RATE, Settings

ALLOWED_EXTENSIONS = frozenset({
    ".mp3", ".wav", ".flac", ".m4a", ".aac", ".ogg", ".oga", ".opus", ".wma", ".webm",
    ".mp4", ".mkv", ".mov", ".avi", ".m4v", ".mpeg", ".mpg", ".3gp",
})
_RECORDING_ID = re.compile(r"^[0-9a-f]{16}$")


class IngestError(ValueError):
    """A problem with the input file that the user can read and understand."""


@dataclass(frozen=True)
class Recording:
    id: str            # first 16 hex characters of the SHA-256 of the file content
    name: str          # safe display name (from the client file name)
    wav_path: Path     # 16 kHz mono 16-bit WAV in the cache directory
    duration_s: float
    source_bytes: int


def safe_filename(name: str, max_len: int = 120) -> str:
    """Reduce any client file name to a harmless base name.

    Removes directory parts (both separators), control characters, leading dots and every
    character outside ``[A-Za-z0-9._ -]``. Never returns an empty string, ``.`` or ``..``.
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
    """Recording id: first 16 hex characters of the SHA-256 of the file content."""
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


def wav_duration(path: str | Path) -> float:
    with wave.open(str(path), "rb") as w:
        return w.getnframes() / float(w.getframerate())


def decode_to_wav(src: str | Path, dst: str | Path, timeout: float = 3600, max_seconds: float | None = None) -> float:
    """Decode any audio or video file to 16 kHz mono 16-bit PCM WAV. Returns the duration (s).

    ``max_seconds``: stop decoding after this many seconds (the caller then sees a duration
    above its limit and rejects the file, without decoding the whole of a very long file).
    """
    src = Path(src).resolve()
    dst = Path(dst).resolve()
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".part")
    cmd = [
        find_ffmpeg(), "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
        "-i", str(src), "-vn", "-sn", "-dn", "-ac", "1", "-ar", str(SAMPLE_RATE),
        "-c:a", "pcm_s16le",
    ]
    if max_seconds:
        cmd += ["-t", f"{max_seconds:.3f}"]
    cmd += ["-f", "wav", str(tmp)]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        tmp.unlink(missing_ok=True)
        raise IngestError("ffmpeg timed out while decoding the file") from exc
    if proc.returncode != 0 or not tmp.exists():
        tmp.unlink(missing_ok=True)
        lines = (proc.stderr or "").strip().splitlines()
        raise IngestError("ffmpeg could not decode the file: " + (lines[-1] if lines else "no audio stream"))
    try:
        duration = wav_duration(tmp)
    except (wave.Error, EOFError) as exc:
        tmp.unlink(missing_ok=True)
        raise IngestError("decoded audio is not a valid WAV file") from exc
    if duration <= 0.1:
        tmp.unlink(missing_ok=True)
        raise IngestError("file contains no audio")
    os.replace(tmp, dst)
    return duration


def ingest(path: str | Path, settings: Settings | None = None, display_name: str | None = None) -> Recording:
    """Validate ``path`` and return a :class:`Recording` with a 16 kHz mono WAV in the cache.

    The same file content always gives the same id and re-uses the cached WAV.
    """
    settings = settings or Settings()
    src = Path(path)
    if not src.is_file():
        raise IngestError("input is not a file")
    name = safe_filename(display_name or src.name)
    check_extension(name)
    size = src.stat().st_size
    if size == 0:
        raise IngestError("file is empty")
    if size > settings.max_upload_bytes:
        raise IngestError(f"file is larger than the limit of {settings.max_upload_mb} MB")
    rid = content_hash(src)
    wav = settings.cache_dir / "wav" / f"{rid}.wav"
    if wav.is_file():
        duration = wav_duration(wav)
    else:
        duration = decode_to_wav(src, wav, max_seconds=settings.max_duration_s + 1.0)
    if duration > settings.max_duration_s:
        wav.unlink(missing_ok=True)
        raise IngestError(f"recording is longer than the limit of {settings.max_duration_s / 3600:.1f} hours")
    return Recording(id=rid, name=name, wav_path=wav, duration_s=duration, source_bytes=size)


def read_wav(path: str | Path):
    """Return the samples of a 16-bit mono WAV as float32 in [-1, 1], with the sample rate."""
    import numpy as np

    with wave.open(str(path), "rb") as w:
        sr, channels = w.getframerate(), w.getnchannels()
        frames = w.readframes(w.getnframes())
    audio = np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768.0
    if channels > 1:
        audio = audio.reshape(-1, channels).mean(axis=1)
    return audio, sr
