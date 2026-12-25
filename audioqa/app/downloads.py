from __future__ import annotations

import hashlib
import http.client
import json
import shutil
import threading
import time
import urllib.error
import urllib.request
import zipfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import httpx2

from audioqa.asr import resolve_model_path
from audioqa.config import REVISIONS, Settings

from . import ollama
from .errors import DISK_FULL, JobError, is_disk_full
from .index import EMBEDDER
from .paths import Paths

Progress = Callable[[int, int], None]
MODEL_FILES = ["*.json", "*.jinja", "*.safetensors", "*.yaml", "*.bin", "*.npz", "*.txt", "*.model"]
RERANKER = "Qwen/Qwen3-Reranker-0.6B"
FREE_SPACE_MARGIN = 3_000_000_000
STOPPED = "The download stopped. Check the internet connection and continue; finished parts are kept."
NETWORK_ERRORS = (OSError, httpx2.HTTPError, http.client.HTTPException)
TOKENIZER_FILES = ("config.json", "tokenizer.json", "tokenizer_config.json")
NEEDED_FILES = {
    "speech": (*TOKENIZER_FILES, "processor_config.json"),
    "speakers": ("config.json", "processor_config.json"),
}


def _stopped(exc: Exception, folder: Path) -> JobError:
    return JobError(DISK_FULL if is_disk_full(exc, folder) else STOPPED)


@dataclass(frozen=True)
class Item:
    id: str
    label: str
    size: int


def items() -> list[Item]:
    runtime = ollama.download_for_this_computer()
    return [
        Item("speech", "Speech to text", 4_290_000_000),
        Item("speakers", "Speaker detection", 400_000_000),
        Item("search", "Search", 1_190_000_000),
        Item("ranking", "Result ranking", 1_190_000_000),
        Item("runtime", "Answer engine", runtime.size if runtime else 0),
        Item("answers", "Answer model", 6_600_000_000),
    ]


def repositories() -> dict[str, str]:
    settings = Settings()
    return {"speech": settings.cohere_model, "speakers": settings.nemotron_model, "search": EMBEDDER.hf_id, "ranking": RERANKER}


def _marker(paths: Paths, repo: str) -> Path:
    return paths.state / f"{repo.replace('/', '--')}.incomplete"


def _snapshot_complete(folder: Path, needed: tuple[str, ...] = TOKENIZER_FILES) -> bool:
    index = folder / "model.safetensors.index.json"
    if index.is_file():
        weights = set(json.loads(index.read_text())["weight_map"].values())
    else:
        weights = {"model.safetensors"}
    return all((folder / name).is_file() for name in (*needed, *weights))


def repository_ready(paths: Paths, key: str) -> bool:
    from huggingface_hub import try_to_load_from_cache

    repo = repositories()[key]
    config = try_to_load_from_cache(repo, "config.json", revision=REVISIONS.get(repo))
    if _marker(paths, repo).exists() or not isinstance(config, str) or not _snapshot_complete(
            Path(config).parent, NEEDED_FILES.get(key, TOKENIZER_FILES)):
        return False
    if key in ("speech", "speakers"):
        try:
            resolve_model_path(repo, offline=True)
        except (OSError, ValueError):
            return False
    return True


def missing(paths: Paths, runtime: ollama.OllamaRuntime) -> list[Item]:
    ready = {key for key in repositories() if repository_ready(paths, key)}
    if runtime.installed():
        ready.add("runtime")
        try:
            host = runtime.ensure_running()
            if ollama.has_model(host):
                ready.add("answers")
                ollama.warn_if_untested(host)
        except JobError:
            ready.discard("runtime")
    return [i for i in items() if i.id not in ready]


def check_space(paths: Paths, needed: int) -> None:
    from huggingface_hub.constants import HF_HUB_CACHE

    for folder in (paths.root, Path(HF_HUB_CACHE)):
        while not folder.exists():
            folder = folder.parent
        free = shutil.disk_usage(folder).free
        if free < needed + FREE_SPACE_MARGIN:
            raise JobError(f"There is not enough free disk space. The download needs {(needed + FREE_SPACE_MARGIN) / 1e9:.0f} GB "
                           f"and the disk has {free / 1e9:.0f} GB free.")


def fetch_repository(paths: Paths, repo: str, progress: Progress) -> None:
    from huggingface_hub import HfApi, snapshot_download
    from huggingface_hub.constants import HF_HUB_CACHE
    from huggingface_hub.utils import filter_repo_objects

    marker = _marker(paths, repo)
    marker.touch()
    try:
        files = HfApi().model_info(repo, revision=REVISIONS.get(repo), files_metadata=True).siblings or []
        total = sum(f.size or 0 for f in filter_repo_objects(files, allow_patterns=MODEL_FILES, key=lambda f: f.rfilename))
        blobs = Path(HF_HUB_CACHE) / f"models--{repo.replace('/', '--')}" / "blobs"
        finished = threading.Event()

        def watch() -> None:
            while not finished.wait(0.5):
                progress(min(_folder_size(blobs), total), total)

        watcher = threading.Thread(target=watch, daemon=True)
        watcher.start()
        try:
            snapshot_download(repo, revision=REVISIONS.get(repo), allow_patterns=MODEL_FILES)
        finally:
            finished.set()
            watcher.join()
    except NETWORK_ERRORS as exc:
        raise _stopped(exc, Path(HF_HUB_CACHE)) from exc
    marker.unlink()
    progress(total, total)


def _folder_size(folder: Path) -> int:
    size = 0
    for f in folder.glob("*"):
        try:
            size += f.stat().st_size
        except OSError:
            continue
    return size


def fetch_runtime(paths: Paths, progress: Progress) -> None:
    download = ollama.download_for_this_computer()
    if download is None:
        raise JobError("The answer engine is not available for this type of computer.")
    archive = paths.ollama / download.url.rsplit("/", 1)[1]
    archive.parent.mkdir(parents=True, exist_ok=True)
    _download(download, archive, progress)
    target = paths.ollama / ollama.VERSION
    unpacked = paths.ollama / f"{ollama.VERSION}.unpacking"
    shutil.rmtree(unpacked, ignore_errors=True)
    _unpack(archive, unpacked)
    shutil.rmtree(target, ignore_errors=True)
    unpacked.rename(target)
    archive.unlink()


def _download(download: ollama.Download, archive: Path, progress: Progress) -> None:
    done = archive.stat().st_size if archive.exists() else 0
    headers = {"User-Agent": "audio-qa", **({"Range": f"bytes={done}-"} if done else {})}
    try:
        with urllib.request.urlopen(urllib.request.Request(download.url, headers=headers), timeout=60) as response:
            if response.status != 206:
                done = 0
            total = done + int(response.headers["Content-Length"])
            reported = 0.0
            with open(archive, "ab" if done else "wb") as f:
                while block := response.read(1 << 20):
                    f.write(block)
                    done += len(block)
                    if time.monotonic() - reported > 0.5:
                        reported = time.monotonic()
                        progress(done, total)
            if done < total:
                raise ConnectionError("the server closed the connection early")
    except urllib.error.HTTPError as exc:
        if exc.code != 416:
            raise JobError("The answer engine could not be downloaded. Try again later.") from exc
    except NETWORK_ERRORS as exc:
        raise _stopped(exc, archive.parent) from exc
    with open(archive, "rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    if digest != download.sha256:
        archive.unlink()
        raise JobError("The downloaded answer engine is damaged. Start the download again.")
    progress(done, done)


def _unpack(archive: Path, folder: Path) -> None:
    if archive.suffix == ".zip":
        with zipfile.ZipFile(archive) as z:
            z.extractall(folder)
        return
    import tarfile

    import zstandard

    with open(archive, "rb") as f, zstandard.ZstdDecompressor().stream_reader(f) as raw, tarfile.open(fileobj=raw, mode="r|") as tar:
        tar.extractall(folder, filter="data")


def fetch_answer_model(host: str, expected: int, progress: Progress) -> None:
    layers: dict[str, tuple[int, int]] = {}
    body = json.dumps({"model": ollama.ANSWER_MODEL, "stream": True}).encode()
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    reported = 0.0
    finished = False
    try:
        with opener.open(urllib.request.Request(host + "/api/pull", data=body), timeout=600) as response:
            for line in response:
                try:
                    event = json.loads(line)
                except ValueError:
                    break
                finished = event.get("status") == "success"
                if "error" in event:
                    raise JobError(f"The answer model could not be downloaded. Ollama says: {event['error']}")
                if "total" in event:
                    layers[event["digest"]] = (event.get("completed", 0), event["total"])
                if layers and time.monotonic() - reported > 0.5:
                    reported = time.monotonic()
                    done, total = (sum(v) for v in zip(*layers.values(), strict=True))
                    progress(done, max(total, expected))
    except NETWORK_ERRORS as exc:
        raise JobError(STOPPED) from exc
    if not finished:
        raise JobError(STOPPED)
