"""Parts of the application without a server or a process."""

import errno
import json
import multiprocessing
import sqlite3
import threading
import urllib.error
import urllib.request
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from audioqa import lc
from audioqa.app import downloads, gpu_check, models, ollama, service, shortcut, worker
from audioqa.app.database import Database
from audioqa.app.engine import outcome_of
from audioqa.app.errors import DISK_FULL, JobError, job_message
from audioqa.app.estimate import STAGES, Estimator
from audioqa.app.gpu_check import Gpu
from audioqa.app.index import LibraryIndex
from audioqa.app.locate import supporting_lines
from audioqa.app.models import TOO_LONG, TOO_LONG_MANY, ModelHost, PromptSizeCheck, is_out_of_memory, loudness_peaks
from audioqa.retrieval import CHUNKERS, with_header
from audioqa.retrieval.embed import FakeEmbedder
from audioqa.transcript import Segment, Transcript, Word

from fake_chat import fake_chat

ROOT = Path(__file__).resolve().parents[2]


def transcript(rid="a" * 16, texts=("The budget is four euros too high.", "Lunch is at noon.", "Plastic makes the case cheap.")):
    return Transcript(rid, "Meeting.wav", 60.0, [Segment(f"{rid}-{i}", f"SPEAKER_0{i % 2}", i * 10.0, i * 10.0 + 9, t, [Word(t, 0, 1)])
                                                for i, t in enumerate(texts)])


def fill(index, t):
    chunks = CHUNKERS["turn50_o1"](t.segments, t.recording_id)
    texts = [with_header(c, t.name) for c in chunks]
    index.replace_recording(t.recording_id, t.name, t.duration_s, chunks, FakeEmbedder(index.dim).encode_documents(texts), texts)


# ---- index
def test_index_replace_and_remove(tmp_path):
    index = LibraryIndex(tmp_path / "i.sqlite", dim=64)
    first, second = transcript(), transcript("b" * 16, ("Solar cells are an idea.",))
    fill(index, first)
    count = index.count()
    fill(index, first)
    fill(index, second)
    assert index.count(first.recording_id) == count
    index.remove_recording(first.recording_id)
    assert index.count(first.recording_id) == 0
    assert index.bm25_search("budget plastic") == []
    vector = FakeEmbedder(64).encode_queries(["budget"])[0]
    assert {h.recording_id for h in index.dense_search(vector)} == {second.recording_id}
    index.db.execute("INSERT INTO chunks_fts(chunks_fts, rank) VALUES ('integrity-check', 0)")
    assert index.db.execute("SELECT COUNT(*) FROM indexed_texts").fetchone()[0] == index.count()


def test_failed_write_changes_nothing(tmp_path):
    index = LibraryIndex(tmp_path / "i.sqlite", dim=64)
    t = transcript()
    fill(index, t)
    chunks = CHUNKERS["turn50_o1"](t.segments, t.recording_id)
    with pytest.raises(ValueError, match="dim"):
        index.replace_recording(t.recording_id, t.name, 1.0, chunks, np.zeros((len(chunks), 3)), ["x"] * len(chunks))
    assert index.bm25_search("budget")


# ---- citations
def test_playback_starts_at_the_supporting_line():
    lines = supporting_lines(transcript(), 0, 60, "Why is the case cheap?", "The case is cheap because it is plastic.")
    assert [line.text for line in lines] == ["Plastic makes the case cheap."]
    assert supporting_lines(transcript(), 100, 200, "x", "y") == []


def test_quote_ends_with_a_full_sentence():
    t = transcript(texts=("Without the display we could save ourselves", "Never mind.", "x"))
    t.segments[1].speaker = t.segments[0].speaker
    assert len(supporting_lines(t, 0, 5, "display", "save")) == 1
    assert [s.text for s in supporting_lines(t, 0, 60, "display", "save")][-1] == "Never mind."


def test_playback_on_a_real_meeting():
    t = Transcript.from_json((ROOT / "eval/results/transcripts/ES2004a.json").read_text())
    target = next(s for s in t.segments if "twenty five" in s.text)
    lines = supporting_lines(t, 0, 180, "How long is the meeting?", "They have twenty five minutes for it.")
    assert abs(lines[0].start - target.start) < 20


# ---- time estimate
def test_estimate_counts_down_and_learns():
    now = [0.0]
    e = Estimator({"asr": 0.01}, clock=lambda: now[0])
    e.update("ingest", 0.0)
    assert e.remaining_s() is None and e.overall_fraction() == 0.0
    e.duration_s = 1000.0
    seen, fractions = [], []
    for stage in STAGES:
        for fraction in (0.0, 0.5, 1.0):
            e.update(stage, fraction)
            seen.append(e.remaining_s())
            fractions.append(e.overall_fraction())
            now[0] += 10 if stage == "asr" else 0.5
    assert seen[0] > 10 and seen[-1] < 1
    assert fractions == sorted(fractions) and fractions[-1] == pytest.approx(1.0)
    assert e.learned_costs()["asr"] > 0.01


# ---- database
def test_database_refuses_a_newer_library(tmp_path):
    path = tmp_path / "app.sqlite"
    Database(path)
    Database(path)
    db = sqlite3.connect(path)
    db.execute("PRAGMA user_version=99")
    db.close()
    with pytest.raises(RuntimeError, match="newer version"):
        Database(path)


def test_deleting_a_recording_deletes_open_questions_about_it(tmp_path):
    db = Database(tmp_path / "app.sqlite")
    a, b = transcript(), transcript("b" * 16)
    db.add_recording(a, [0.1])
    db.add_recording(b, [0.1])
    db.add_question(a.recording_id, "both?", [a.recording_id, b.recording_id])
    db.delete_recording(b.recording_id)
    assert db.questions(a.recording_id) == []
    assert db.transcript(a.recording_id) == a


@pytest.mark.parametrize(("reason", "outcome"), [(None, "answered"), ("model_flag", "not_found"), ("no_evidence", "not_found"),
                                                 ("invalid_output", "unusable"), ("empty_answer", "unusable"),
                                                 ("no_valid_citation", "unsupported"), ("score_floor", "unsupported")])
def test_refusal_reasons(reason, outcome):
    assert outcome_of(reason) == outcome


# ---- models
class FakeSpeechModel:
    name = "fake"

    def __init__(self, log, label, result, fail_above=None, settings=None):
        self.log, self.label, self.result, self.fail_above, self.settings = log, label, result, fail_above, settings

    def load(self):
        self.log.append(f"{self.label} load")

    def unload(self):
        self.log.append(f"{self.label} unload")

    def transcribe(self, audio, progress=None):
        if self.fail_above and self.settings.asr_batch_size > self.fail_above:
            raise RuntimeError("CUDA out of memory")
        return self.result

    def diarize(self, audio):
        return self.result


@pytest.fixture
def host(paths, monkeypatch):
    from audioqa import Turn

    h = ModelHost(paths)
    h.log = []
    h.transcriber.asr = FakeSpeechModel(h.log, "asr", [Word("hello", 0.1, 0.4)], settings=h.settings)
    h.transcriber.diarizer = FakeSpeechModel(h.log, "diarizer", [Turn("X", 0, 1)])
    monkeypatch.setattr(h, "_add_to_index", lambda t: h.log.append("index"))
    return h


def run(host, path):
    events = []
    result = host.transcribe(path, "a.wav", None, lambda s, f: events.append(s), lambda rid, s: True)
    return result, list(dict.fromkeys(events))


@pytest.fixture
def wav(tmp_path):
    from conftest_tone import write_tone

    return write_tone(tmp_path / "a.wav", 2)


needs_ffmpeg = pytest.mark.skipif(__import__("shutil").which("ffmpeg") is None, reason="ffmpeg not installed")


@needs_ffmpeg
def test_speech_models_are_never_loaded_together(host, wav):
    (t, peaks), stages = run(host, wav)
    assert t.segments[0].text == "hello" and max(peaks) == 1.0
    assert tuple(stages) == STAGES
    log = host.log
    assert log.index("asr unload") < log.index("diarizer load")
    assert log.index("diarizer unload", log.index("diarizer load")) < log.index("index")


@needs_ffmpeg
def test_smaller_batches_after_out_of_memory(host, wav):
    host.transcriber.asr.fail_above = 2
    run(host, wav)
    assert host.settings.asr_batch_size == 2
    host.transcriber.asr.fail_above = 0.5
    with pytest.raises(JobError, match="ran out of memory"):
        run(host, wav)


@needs_ffmpeg
def test_file_without_speech(host, wav):
    host.transcriber.asr.result = []
    with pytest.raises(JobError, match="No speech"):
        run(host, wav)


def test_out_of_memory_detection():
    assert is_out_of_memory(RuntimeError("CUDA error: out of memory"))
    assert not is_out_of_memory(ValueError("out of memory")) and not is_out_of_memory(RuntimeError("shape"))


def test_peaks_of_silence():
    assert loudness_peaks(np.zeros(5000, dtype=np.float32)) == [0.0] * 1000
    assert loudness_peaks(np.zeros(0, dtype=np.float32)) == []


# ---- graphics card
def test_graphics_card_check():
    card = Gpu("GPU-1", "NVIDIA GeForce RTX 4070 Laptop GPU", 8188, "620")
    small = Gpu("GPU-2", "NVIDIA GeForce GTX 1650", 4096, "620")
    assert gpu_check.check([small, card]).supported
    assert "has 4 GB" in gpu_check.check([small]).message
    assert "None was found" in gpu_check.check([]).message


def test_graphics_card_list(monkeypatch):
    monkeypatch.setattr(gpu_check.shutil, "which", lambda _: "nvidia-smi")
    monkeypatch.setattr(gpu_check.subprocess, "run", lambda *a, **k: type("R", (), {"stdout": "GPU-1, RTX 4070, 8188, 620.85\nbroken\n"}))
    assert gpu_check.list_gpus() == [Gpu("GPU-1", "RTX 4070", 8188, "620.85")]


# ---- downloads
class Response:
    def __init__(self, data, status=200):
        self.data, self.status, self.headers = data, status, {"Content-Length": str(len(data))}

    def __enter__(self):
        return self

    def __exit__(self, *_):
        pass

    def read(self, _):
        out, self.data = self.data, b""
        return out


def test_download_continues_and_checks_the_file(tmp_path, monkeypatch):
    import hashlib

    content = b"0123456789"
    archive = tmp_path / "x.zip"
    archive.write_bytes(content[:4])
    requests = []

    def urlopen(request, timeout):
        requests.append(request.get_header("Range"))
        return Response(content[4:], 206)

    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    good = ollama.Download("https://example.com/x.zip", hashlib.sha256(content).hexdigest(), 10)
    downloads._download(good, archive, lambda *_: None)
    assert requests == ["bytes=4-"] and archive.read_bytes() == content

    monkeypatch.setattr(urllib.request, "urlopen", lambda request, timeout: Response(b"changed", 200))
    with pytest.raises(JobError, match="damaged"):
        downloads._download(good, archive, lambda *_: None)
    assert not archive.exists()


def test_repository_is_ready_only_when_all_weights_are_there(tmp_path):
    (tmp_path / "config.json").write_text("{}")
    assert not downloads._snapshot_complete(tmp_path)
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"a": "1.safetensors", "b": "2.safetensors"}}))
    (tmp_path / "1.safetensors").touch()
    assert not downloads._snapshot_complete(tmp_path)
    (tmp_path / "2.safetensors").touch()
    assert downloads._snapshot_complete(tmp_path)


def test_model_in_the_cache_is_found_without_a_network(tmp_path, paths, monkeypatch):
    cache = tmp_path / "models--microsoft--harrier-oss-v1-0.6b"
    folder = cache / "snapshots" / ("a" * 40)
    folder.mkdir(parents=True)
    (cache / "refs").mkdir()
    (cache / "refs" / "main").write_text("a" * 40)
    monkeypatch.setattr("huggingface_hub.constants.HF_HUB_CACHE", str(tmp_path))
    assert not downloads.repository_ready(paths, "search")
    (folder / "config.json").write_text("{}")
    assert not downloads.repository_ready(paths, "search")
    (folder / "model.safetensors").touch()
    assert downloads.repository_ready(paths, "search")
    downloads._marker(paths, downloads.repositories()["search"]).touch()
    assert not downloads.repository_ready(paths, "search")


def test_not_enough_disk_space(paths):
    with pytest.raises(JobError, match="free disk space"):
        downloads.check_space(paths, 10**18)


def test_own_answer_server_does_not_collect_memory(paths, monkeypatch):
    started = {}

    class Process:
        pid = 1

        def __init__(self, command, env, **_):
            started.update(env)

    runtime = ollama.OllamaRuntime(paths)
    monkeypatch.setattr(runtime, "program", lambda: "ollama")
    monkeypatch.setattr(ollama.subprocess, "Popen", Process)
    monkeypatch.setattr(ollama, "responds", lambda host: bool(started))
    monkeypatch.setattr(runtime, "find", lambda: None)
    assert runtime.ensure_running() == ollama.PRIVATE_HOST
    assert started["LLAMA_ARG_CACHE_RAM"] == "0"


# ---- start, stop, menu entry
def test_no_server_runs(paths):
    assert service.running_url(paths) is None
    (paths.state / "server.json").write_text(json.dumps({"url": "http://127.0.0.1:9", "instance": "x"}))
    assert service.running_url(paths) is None
    assert service.stop(paths) is False


def test_start_stop_and_remove(paths, monkeypatch, capsys):
    from audioqa.app import cli

    monkeypatch.setenv("AUDIOQA_HOME", str(paths.root))
    monkeypatch.setenv("PYTHONPATH", str(ROOT))
    monkeypatch.setattr(shortcut, "remove", lambda: None)
    url = service.start_in_background(paths)
    assert service.start_in_background(paths) == url == service.running_url(paths)
    with pytest.raises(SystemExit) as done:
        cli.main(["uninstall", "--delete-library"])
    assert done.value.code == 0 and "Deleted all" in capsys.readouterr().out
    assert not paths.root.exists()


@pytest.mark.skipif("sys.platform != 'linux'")
def test_menu_entry(paths, tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "share"))
    entry = shortcut.install(paths)
    text = entry.read_text()
    assert 'audio-qa-app" open' in text and "Terminal=false" in text
    assert Path(next(line for line in text.splitlines() if line.startswith("Icon=")).split("=")[1]).is_file()
    shortcut.remove()
    assert not entry.exists()


# ---- size of the prompt
class WordTokenizer:
    """One token for each word."""

    @staticmethod
    def encode(text, add_special_tokens=True):
        return text.split()


class KeepOrder:
    tok = WordTokenizer()

    @staticmethod
    def score(question, docs):
        return [1 - i / 100 for i in range(len(docs))]


@pytest.fixture
def asking(paths, monkeypatch):
    """``ask(texts of one speaker for each recording)`` and the requests that reached the answer model."""
    monkeypatch.setattr(ollama, "load_model", lambda host: None)
    host = ModelHost(paths)
    host._embedder, host._reranker = FakeEmbedder(host.index.dim), KeepOrder()
    requests = []

    def make_chat(_model, _host, **options):
        chat, recorder = fake_chat(json.dumps({"answer": "x", "citations": [1], "answerable": True}), **options)
        recorder.calls = requests
        return chat

    monkeypatch.setattr(models, "lc", SimpleNamespace(make_chat=make_chat))

    def ask(*word_counts):
        ids = [str(i) * 16 for i in range(len(word_counts))]
        for rid, count in zip(ids, word_counts, strict=True):
            t = Transcript(rid, "Talk.wav", 60.0, [Segment(f"{rid}-0", "SPEAKER_00", 0, 60, " ".join(["budget"] * count), [])])
            chunks = CHUNKERS["turn500_o2"](t.segments, rid)
            texts = [with_header(c, t.name) for c in chunks]
            host.index.replace_recording(rid, t.name, t.duration_s, chunks, host._embedder.encode_documents(texts), texts)
        return host.ask("What about the budget?", ids, {}, "http://127.0.0.1:1", lambda stage: None)

    return ask, requests


def test_prompt_that_fits_is_sent(asking):
    ask, requests = asking
    assert ask(3000, 3000).answer == "x"
    assert len(requests) == 1


@pytest.mark.parametrize(("word_counts", "message"), [((8000,), TOO_LONG), ((3000, 3000, 3000), TOO_LONG_MANY)])
def test_prompt_that_is_too_long_is_an_error_and_is_not_sent(asking, word_counts, message):
    ask, requests = asking
    with pytest.raises(JobError, match=message[:60]):
        ask(*word_counts)
    assert requests == []


def test_prompt_limit_leaves_room_for_the_answer():
    chat = lc.make_chat(ollama.ANSWER_MODEL, "http://127.0.0.1:1", num_ctx=ollama.CONTEXT_TOKENS)
    limit = chat.num_ctx - chat.num_predict - models.CHAT_FORMAT_TOKENS
    assert limit == 7552
    check = PromptSizeCheck(WordTokenizer(), limit, "too long")
    from langchain_core.messages import HumanMessage

    check.on_chat_model_start({}, [[HumanMessage("w " * limit)]])
    with pytest.raises(JobError):
        check.on_chat_model_start({}, [[HumanMessage("w " * (limit + 1))]])


# ---- full disk
def test_full_disk_is_explained(tmp_path, monkeypatch):
    db = sqlite3.connect(tmp_path / "small.sqlite")
    db.execute("CREATE TABLE t(x)")
    db.execute("PRAGMA max_page_count=2")
    with pytest.raises(sqlite3.OperationalError) as full:
        db.execute("INSERT INTO t VALUES (?)", ("x" * 100_000,))
    db.close()
    assert job_message(full.value, tmp_path) == DISK_FULL
    assert job_message(OSError(errno.ENOSPC, "No space left on device"), tmp_path) == DISK_FULL
    unclear = sqlite3.OperationalError("disk I/O error")
    assert job_message(unclear, tmp_path) != DISK_FULL
    monkeypatch.setattr("shutil.disk_usage", lambda _: SimpleNamespace(free=0))
    assert job_message(unclear, tmp_path) == DISK_FULL
    assert job_message(ValueError("a bug"), tmp_path) != DISK_FULL


def test_full_disk_in_the_model_process_is_explained(tmp_path):
    ours, theirs = multiprocessing.Pipe()

    def run(job):
        raise OSError(errno.ENOSPC, "No space left on device")

    thread = threading.Thread(target=worker.serve, args=(theirs, run, tmp_path))
    thread.start()
    ours.send({"type": "ask"})
    assert ours.recv() == {"type": "failed", "message": DISK_FULL, "restart": False}
    ours.close()
    thread.join(timeout=5)
    assert not thread.is_alive()
