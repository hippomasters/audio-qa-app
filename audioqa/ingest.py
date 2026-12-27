"""Stage 1 - ingest: validate an input file and decode it to 16 kHz mono with FFmpeg.

Safety rules:
* The client file name is never used as a path. It is reduced to a harmless label.
* The stored file is named by content hash (``<id>.wav``), never by the client name.
* FFmpeg gets an absolute path, so a name like ``-i`` can not be read as an option.
* Size and duration limits apply before and after decoding.

FFmpeg ends without an error for many incomplete files, so ``decode_to_wav`` also checks how much was read.
"""

from __future__ import annotations

import errno
import hashlib
import logging
import os
import re
import shutil
import struct
import subprocess
import unicodedata
import wave
from dataclasses import dataclass, field
from pathlib import Path

from .config import SAMPLE_RATE, Settings

log = logging.getLogger(__name__)

ALLOWED_EXTENSIONS = frozenset({
    ".mp3", ".wav", ".flac", ".m4a", ".aac", ".ogg", ".oga", ".opus", ".wma", ".webm",
    ".mp4", ".mkv", ".mov", ".avi", ".m4v", ".mpeg", ".mpg", ".3gp",
})
_RECORDING_ID = re.compile(r"^[0-9a-f]{16}$")
_JOINERS = "\u200c\u200d"  # not printable, but some alphabets need them inside a word
_AUDIO_STREAM = re.compile(r"^  Stream #0:(\d+)[^\n]*?: Audio: (\S+)", re.M)
_CHANNELS = re.compile(r"^  Stream #0:(\d+)[^\n]*?: Audio: [^\n]*?\b(\d+) channels", re.M)  # so many channels, no names for them
_VIDEO_STREAM = re.compile(r"^  Stream #0:\d+[^\n]*?: Video: (?![^\n]*\(attached pic\))", re.M)
_DURATION = re.compile(r"^  Duration: (\d+):(\d+):(\d+\.\d+)", re.M)
_STEREO = re.compile(r"^  Stream #0:(\d+)[^\n]*?: Audio: [^\n]*?, stereo\b", re.M)
_LEVEL = re.compile(r"^\[volumedetect@(both|left)(\d+) @ [^\]]*\] mean_volume: (-?[\d.]+) dB", re.M)
_READ_STOPPED = ("Error during demuxing", "File ended prematurely", ": partial file")
CANCELLED_LEVEL = 0.003  # -50 dB; a stereo file whose mix is below this can have two opposite channels
MAX_BAD_PACKETS = 20    # about half a second of sound; good files can have some bad packets at the start or the end
_ASF_FILE = bytes.fromhex("3026b2758e66cf11a6d900aa0062ce6c")        # WMA: start of the file, then the block with its size
_ASF_PROPERTIES = bytes.fromhex("a1dcab8c47a9cf118ee400c00c205365")


class IngestError(ValueError):
    """A problem with the input file that the user can read and understand."""


@dataclass(frozen=True)
class Recording:
    id: str            # first 16 hex characters of the SHA-256 of the file content
    name: str          # safe display name (from the client file name)
    wav_path: Path     # 16 kHz mono 16-bit WAV in the cache directory
    duration_s: float
    source_bytes: int
    warning: str | None = None  # set when a part of the file could not be read


@dataclass(frozen=True)
class Probe:
    tracks: list[int]           # stream numbers of the audio tracks that FFmpeg can decode
    duration_s: float | None    # length of the audio in the file header; None when unknown or only estimated
    is_mp3: bool = False
    microphones: dict[int, int] = field(default_factory=dict)  # track -> channels, for 3 or more channels without names
    stereo: list[int] = field(default_factory=list)  # audio tracks with two channels


def safe_filename(name: str, max_len: int = 120) -> str:
    """Reduce any client file name to a harmless base name for display.

    Letters of all alphabets stay. Directory parts (both separators), control characters, characters that
    change the text direction, leading dots and the characters that Windows does not allow go.
    Never returns an empty string, ``.`` or ``..``.
    """
    name = unicodedata.normalize("NFC", name or "")
    name = name.replace("\\", "/").split("/")[-1]
    name = "".join(ch for ch in name if ch.isprintable() or ch in _JOINERS)
    name = re.sub(r'[<>:"|?*]+', "_", name).strip(f" .{_JOINERS}")
    name = re.sub(r"\.{2,}", ".", name)
    if len(name) > max_len:
        stem, ext = os.path.splitext(name)
        name = (stem[: max(0, max_len - len(ext))] + ext)[:max_len]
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


def _run_ffmpeg(args: list[str], timeout: float) -> tuple[int, str]:
    proc = subprocess.run([find_ffmpeg(), "-nostdin", "-hide_banner", *args], capture_output=True, timeout=timeout)
    return proc.returncode, proc.stderr.decode("utf-8", "replace").replace("\r\n", "\n")


def probe(src: Path) -> Probe:
    """Audio tracks and length as the file header gives them."""
    _, text = _run_ffmpeg(["-guess_layout_max", "2", "-i", str(src)], timeout=120)  # name no more than two channels
    tracks = list(dict.fromkeys(int(n) for n, codec in _AUDIO_STREAM.findall(text) if codec.rstrip(",") != "none"))
    m = _DURATION.search(text)
    known = m and "Estimating duration" not in text and not _VIDEO_STREAM.search(text)  # a video can be longer than its sound
    unnamed = {int(n): int(count) for n, count in _CHANNELS.findall(text)}
    named = {int(n) for n in _STEREO.findall(text)}
    return Probe(tracks, int(m[1]) * 3600 + int(m[2]) * 60 + float(m[3]) if known else None, "\nInput #0, mp3," in "\n" + text,
                 {n: count for n, count in unnamed.items() if count > 2 and n in tracks}, [n for n in tracks if n in named or unnamed.get(n) == 2])


def ends_early(src: Path) -> bool:
    """True when the last part of an Ogg, WAV, AVI or WMA file is missing. FFmpeg does not always report this."""
    size = src.stat().st_size
    with open(src, "rb") as fh:
        head = fh.read(12)
        if head[:4] == b"RIFF":
            declared = struct.unpack("<I", head[4:8])[0]
            return declared not in (0, 0xFFFFFFFF) and declared + 8 > size + 4096  # programs that record to a pipe leave 0 or the maximum
        if head == _ASF_FILE[:12]:
            block = fh.read(1 << 16)
            at = block.find(_ASF_PROPERTIES)
            if at < 0 or len(block) < at + 92:
                return False
            live = block[at + 88] & 1
            return not live and struct.unpack("<Q", block[at + 40: at + 48])[0] > size + 4096
        if head[:4] != b"OggS":
            return False
        start = max(0, size - (1 << 17))  # a page has at most 65,307 bytes
        fh.seek(start)
        tail = fh.read()
    at = tail.rfind(b"OggS")
    if at < 0:
        return False
    if len(tail) < at + 27 or len(tail) < at + 27 + tail[at + 26]:
        return True
    n = tail[at + 26]
    return len(tail) < at + 27 + n + sum(tail[at + 27: at + 27 + n])


def _clock(seconds: float) -> str:
    s = round(seconds)
    return f"{s // 3600}:{s % 3600 // 60:02d}:{s % 60:02d}" if s >= 3600 else f"{s // 60}:{s % 60:02d}"


def _missing_part(src: Path, info: Probe, duration: float, code: int, messages: str) -> str | None:
    """A sentence for the user when a part of the file could not be read.

    The number of bad packets says nothing for MP3: a cover picture at the end of a good file gives more of them
    than a damaged part. So an MP3 file without its length in the header gets no warning.
    """
    bad_packets = 0 if info.is_mp3 else messages.count("Invalid data found")
    if info.duration_s and info.duration_s - duration > max(2.0, 0.01 * info.duration_s):
        return f"This file is incomplete or damaged. Only {_clock(duration)} of {_clock(info.duration_s)} could be read."
    if code or ends_early(src) or any(m in messages for m in _READ_STOPPED) or bad_packets > MAX_BAD_PACKETS:
        return f"This file is incomplete or damaged. {_clock(duration)} could be read. Some parts can be missing."
    return None


def _all_microphones(count: int) -> str:
    """Filter for the mean of all channels.

    For channels without names FFmpeg guesses a cinema layout. Then it drops the bass channel, which is the third
    microphone of a 3-channel file and the fourth of a 6- or 8-channel file, and it lowers others.
    """
    return "pan=mono|c0<" + "+".join(f"c{i}" for i in range(count))


def _level(path: Path) -> float:
    """Root mean square of a 16 kHz mono WAV, 0 to 1."""
    audio, _ = read_wav(path)
    return float((audio @ audio / max(len(audio), 1)) ** 0.5)


def _opposite(messages: str) -> list[int]:
    """Tracks whose two channels cancel each other in the mix, from the levels that ``_mix`` measured."""
    level = {(of, int(n)): 10 ** (float(db) / 20) for of, n, db in _LEVEL.findall(messages)}
    return [n for (of, n), both in level.items() if of == "both" and both < CANCELLED_LEVEL and level.get(("left", n), 0) > 10 * both]


def _mix(tracks: list[int], first: dict[int, str], measured: list[int]) -> list[str]:
    """Add all tracks. Each one starts at its own time in the file. The limiter prevents clipping.

    ``first``: track -> filter that makes it mono. ``measured``: stereo tracks whose level FFmpeg writes to its messages.
    """
    levels = "".join(f"[0:{n}]asplit[b{n}][l{n}];[b{n}]pan=mono|c0=0.5*c0+0.5*c1,volumedetect@both{n},anullsink;"
                     f"[l{n}]pan=mono|c0=c0,volumedetect@left{n},anullsink;" for n in measured)
    each = levels + ";".join(f"[0:{n}]{first[n] + ',' if n in first else ''}aresample={SAMPLE_RATE}:async=1:first_pts=0,aformat=channel_layouts=mono[t{n}]" for n in tracks)
    joined = "".join(f"[t{n}]" for n in tracks)
    return ["-filter_complex", f"{each};{joined}amix=inputs={len(tracks)}:duration=longest:normalize=0,alimiter=limit=0.95:level=0[mix]", "-map", "[mix]"]


def decode_to_wav(src: str | Path, dst: str | Path, timeout: float = 3600, max_seconds: float | None = None) -> tuple[float, str | None]:
    """Decode any audio or video file to 16 kHz mono 16-bit PCM WAV. All audio tracks are mixed.

    Returns the duration (s), and a warning when a part of the file could not be read. The warning is also
    stored in the WAV file (``wav_warning``).

    ``max_seconds``: stop decoding after this many seconds (the caller then sees a duration
    above its limit and rejects the file, without decoding the whole of a very long file).
    """
    src = Path(src).resolve()
    dst = Path(dst).resolve()
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".part")
    limit = ["-t", f"{max_seconds:.3f}"] if max_seconds else []

    def decode(select: list[str], tmp: Path = tmp, loglevel: str = "error") -> tuple[int, str, float]:
        code, messages = _run_ffmpeg(["-nostats", "-loglevel", f"repeat+{loglevel}", "-y", "-i", str(src), *select, "-ac", "1", "-ar", str(SAMPLE_RATE),
                                      "-c:a", "pcm_s16le", *limit, "-f", "wav", str(tmp)], timeout)
        if "No space left on device" in messages:
            raise OSError(errno.ENOSPC, "the disk is full")
        try:
            return code, messages, wav_duration(tmp)
        except (OSError, wave.Error, EOFError):
            return code, messages, 0.0

    one_track = ["-vn", "-sn", "-dn"]
    left = tmp.with_name(tmp.name + ".left")
    try:
        info = probe(src)
        warning = None
        if len(info.tracks) == 1 and info.microphones:
            one_track += ["-af", _all_microphones(info.microphones[info.tracks[0]])]
        if len(info.tracks) > 1:
            first = {n: _all_microphones(count) for n, count in info.microphones.items()}
            code, messages, duration = decode(_mix(info.tracks, first, info.stereo), loglevel="info" if info.stereo else "error")
            if opposite := _opposite(messages):
                code, messages, duration = decode(_mix(info.tracks, first | dict.fromkeys(opposite, "pan=mono|c0=c0"), []))
        else:
            code, messages, duration = decode(one_track)
        if len(info.tracks) == 1 and info.stereo and duration > 0.1 and (level := _level(tmp)) < CANCELLED_LEVEL:
            if decode([*one_track, "-af", "pan=mono|c0=c0"], left)[2] > 0.1 and _level(left) > 10 * level:
                os.replace(left, tmp)
        if duration <= 0.1 and len(info.tracks) > 1:
            code, messages, duration = decode(one_track)
            warning = f"Only one of the {len(info.tracks)} audio tracks could be read."
        if duration <= 0.1:
            if code == 0:
                raise IngestError("file contains no audio")
            lines = messages.strip().splitlines()
            log.warning("ffmpeg could not decode the file: %s", lines[-1] if lines else "no audio stream")
            raise IngestError("this file could not be read. It may be damaged, or it may not be an audio or video file.")
        if not (max_seconds and duration >= max_seconds - 0.1):
            warning = _missing_part(src, info, duration, code, messages) or warning
        if warning:
            _store_warning(tmp, warning)
        os.replace(tmp, dst)
    except subprocess.TimeoutExpired as exc:
        raise IngestError("reading this file took too long, so it was stopped") from exc
    finally:
        tmp.unlink(missing_ok=True)
        left.unlink(missing_ok=True)
    return duration, warning


def _store_warning(path: Path, warning: str) -> None:
    """Add the warning as a comment at the end of the WAV file, so that it stays with the audio."""
    text = warning.encode() + b"\0"
    text += b"\0" * (len(text) % 2)
    chunk = b"LIST" + struct.pack("<I", 12 + len(text)) + b"INFOICMT" + struct.pack("<I", len(text)) + text
    with open(path, "r+b") as fh:
        fh.seek(0, os.SEEK_END)
        fh.write(chunk)
        size = fh.tell()
        fh.seek(4)
        fh.write(struct.pack("<I", size - 8))


def wav_warning(path: str | Path) -> str | None:
    """The warning that ``decode_to_wav`` stored in the WAV file."""
    with open(path, "rb") as fh:
        fh.seek(max(0, os.fstat(fh.fileno()).st_size - 1024))
        tail = fh.read()
    at = tail.rfind(b"INFOICMT")
    if at < 8 or tail[at - 8: at - 4] != b"LIST" or at - 8 + 8 + struct.unpack("<I", tail[at - 4: at])[0] != len(tail):
        return None
    return tail[at + 12:].rstrip(b"\0").decode("utf-8", "replace")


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
        duration, warning = wav_duration(wav), wav_warning(wav)
    else:
        duration, warning = decode_to_wav(src, wav, max_seconds=settings.max_duration_s + 1.0)
    if duration > settings.max_duration_s:
        wav.unlink(missing_ok=True)
        raise IngestError(f"recording is longer than the limit of {settings.max_duration_s / 3600:.1f} hours")
    return Recording(id=rid, name=name, wav_path=wav, duration_s=duration, source_bytes=size, warning=warning)


def read_wav(path: str | Path):
    """Return the samples of a 16-bit mono WAV as float32 in [-1, 1], with the sample rate."""
    import numpy as np

    with wave.open(str(path), "rb") as w:
        sr, channels = w.getframerate(), w.getnchannels()
        audio = np.empty(w.getnframes(), dtype=np.float32)
        done = 0
        while frames := w.readframes(60 * sr):  # in parts: a file of 4 hours has 0.9 GB of samples
            part = np.frombuffer(frames, dtype="<i2").astype(np.float32)
            part /= 32768.0
            if channels > 1:
                part = part.reshape(-1, channels).mean(axis=1)
            audio[done: done + len(part)] = part
            done += len(part)
    return audio[:done], sr
