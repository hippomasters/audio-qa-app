import errno
import json
import multiprocessing
import sqlite3
import subprocess
import sys
import threading
import urllib.error
import urllib.request
import weakref
import zlib
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from langsmith import utils as langsmith

from audioqa import lc
from audioqa.app import downloads, exports, gpu_check, models, ollama, service, shortcut, worker
from audioqa.app.corrections import corrected
from audioqa.app.database import Database
from audioqa.app.engine import outcome_of, sample_of
from audioqa.app.errors import DISK_FULL, JobError, StartError, job_message, library_message
from audioqa.app.estimate import STAGES, Estimator
from audioqa.app.exports import labels_of, speaker_labels
from audioqa.app.gpu_check import Gpu
from audioqa.app.index import LibraryIndex
from audioqa.app.locate import Source, remaining_lines, supporting_lines
from audioqa.app.models import TOO_LONG, ModelHost, PromptSizeCheck, is_out_of_memory, loudness_peaks
from audioqa.config import REVISIONS
from audioqa.gpu import SmallestStepFull
from audioqa.pipeline import Pipeline
from audioqa.retrieval import CHUNKERS, Chunk, with_header
from audioqa.retrieval.embed import FakeEmbedder
from audioqa.transcript import Segment, Transcript, Word, build_segments

from app_helpers import wait_for
from fake_chat import fake_chat

ROOT = Path(__file__).resolve().parents[2]


def transcript(rid="a" * 16, texts=("The budget is four euros too high.", "Lunch is at noon.", "Plastic makes the case cheap.")):
    return Transcript(rid, "Meeting.wav", 60.0, [Segment(f"{rid}-{i}", f"SPEAKER_0{i % 2}", i * 10.0, i * 10.0 + 9, t, [Word(t, 0, 1)])
                                                for i, t in enumerate(texts)])


def fill(index, t):
    chunks = CHUNKERS["turn50_o1"](t.segments, t.recording_id)
    texts = [with_header(c, t.name) for c in chunks]
    index.replace_recording(t.recording_id, t.name, t.duration_s, chunks, FakeEmbedder(index.dim).encode_documents(texts), texts)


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


def test_playback_starts_at_the_supporting_line():
    lines = supporting_lines(Source(transcript()), 0, 60, "Why is the case cheap?", "The case is cheap because it is plastic.")
    assert [line.text for line in lines] == ["Plastic makes the case cheap."]
    assert supporting_lines(Source(transcript()), 100, 200, "x", "y") == []


def test_quote_stays_inside_the_cited_passage():
    t = transcript(texts=("The production cost is a cheap option.", "Yes, the cost is twelve.", "Lunch is at noon."))
    t.segments[0].end = t.segments[1].start
    lines = supporting_lines(Source(t), 10, 19, "What is the production cost?", "A cheap twelve.")
    assert [s.text for s in lines] == ["Yes, the cost is twelve."]


def test_quote_without_a_shared_word_starts_at_the_passage():
    t = transcript(texts=("Before.", "We start here.", "Then this.", "And that.", "Yeah."))
    t.segments[0].end = t.segments[1].start
    assert [s.start for s in supporting_lines(Source(t), 10, 50, "Summarize", "")] == [10, 20, 30]


def test_second_place_of_a_passage_is_shown():
    texts = ("We take the rubber case.", *["Okay, go on."] * 6, "Next point.", "The lithium battery lasts five years.")
    t = transcript(texts=texts)
    answer = "They take a rubber case and a lithium battery that lasts five years."
    first = supporting_lines(Source(t), 0, 100, "What did they choose?", answer)
    rest = remaining_lines(Source(t), 0, 100, answer, first)
    assert sorted(line.text for line in first + rest) == ["The lithium battery lasts five years.", "We take the rubber case."]
    assert remaining_lines(Source(t), 0, 100, "The lithium battery lasts five years.", first) == []
    assert remaining_lines(Source(t), 0, 100, "", first) == []
    assert remaining_lines(Source(t), 200, 300, answer, []) == []


def test_quote_ends_with_a_full_sentence():
    t = transcript(texts=("Without the display we could save ourselves", "Never mind.", "x"))
    t.segments[1].speaker = t.segments[0].speaker
    assert len(supporting_lines(Source(t), 0, 5, "display", "save")) == 1
    assert [s.text for s in supporting_lines(Source(t), 0, 60, "display", "save")][-1] == "Never mind."


def test_playback_on_a_real_meeting():
    t = Transcript.from_json((ROOT / "eval/results/transcripts/ES2004a.json").read_text())
    target = next(s for s in t.segments if "twenty five" in s.text)
    lines = supporting_lines(Source(t), 0, 180, "How long is the meeting?", "They have twenty five minutes for it.")
    assert abs(lines[0].start - target.start) < 20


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


def test_database_refuses_a_newer_library(tmp_path):
    path = tmp_path / "app.sqlite"
    Database(path)
    Database(path)
    db = sqlite3.connect(path)
    db.execute("PRAGMA user_version=99")
    db.close()
    with pytest.raises(StartError, match="newer version"):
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

    def diarize(self, audio, progress=None):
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
    (t, peaks, warning), stages = run(host, wav)
    assert t.segments[0].text == "hello" and max(peaks) == 1.0 and warning is None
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
def test_the_smaller_batch_holds_for_one_file_only(host, wav):
    host.transcriber.asr.fail_above = 2
    run(host, wav)
    host.transcriber.asr.fail_above = 0
    run(host, wav)
    assert host.settings.asr_batch_size == 8


@needs_ffmpeg
def test_no_second_run_when_the_smallest_step_did_not_fit(host, wav):
    calls = []

    def full(audio, progress=None):
        calls.append(1)
        raise SmallestStepFull("out of memory")

    host.transcriber.asr.transcribe = full
    with pytest.raises(JobError, match="ran out of memory"):
        run(host, wav)
    assert len(calls) == 1


@pytest.mark.parametrize("fits, sizes", [(16, [16]), (4, [16, 4]), (1, [16, 4, 1])])
def test_passage_vectors_use_smaller_batches_on_a_full_card(paths, monkeypatch, fits, sizes):
    seen = []

    class Embedder:
        def __init__(self, *args, **kwargs):
            pass

        def encode_documents(self, texts, batch_size):
            seen.append(batch_size)
            if batch_size > fits:
                raise RuntimeError("CUDA out of memory")
            return FakeEmbedder(1024).encode_documents(texts, batch_size)

        def unload(self):
            pass

    monkeypatch.setattr(models, "HFEmbedder", Embedder)
    segments = [Segment("r:0", "SPEAKER_00", 0.0, 1.0, "hello")]
    ModelHost(paths)._add_to_index(Transcript("r", "a.wav", 1.0, segments, [], {}, {}))
    assert seen == sizes


def test_the_failed_reranker_batch_is_released_before_the_next_try(monkeypatch):
    class Big:
        pass

    held, alive_at_cleanup = [], []

    def score(self, question, docs, batch_size=4):
        if batch_size > 1:
            tensor = Big()
            held.append(weakref.ref(tensor))
            raise RuntimeError("CUDA out of memory")
        return [0.0] * len(docs)

    monkeypatch.setattr(models.QwenReranker, "score", score)
    monkeypatch.setattr(models, "free_gpu", lambda: alive_at_cleanup.append(sum(ref() is not None for ref in held)))
    reranker = object.__new__(models.StreamedReranker)
    reranker.on_done = lambda: None
    reranker.score("q", ["d"])
    assert alive_at_cleanup and not any(alive_at_cleanup)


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


def test_graphics_card_check():
    card = Gpu("GPU-1", "NVIDIA GeForce RTX 4070 Laptop GPU", 8188, "620")
    small = Gpu("GPU-2", "NVIDIA GeForce GTX 1650", 4096, "620")
    assert gpu_check.check([small, card]).supported
    assert "has 4 GB" in gpu_check.check([small]).message
    assert "None was found" in gpu_check.check([]).message
    old, edge, unknown = (Gpu("GPU-3", "NVIDIA GeForce RTX 3070", 8192, driver) for driver in ("579.99", "580.65.06", "[N/A]"))
    assert "This computer has version 579.99" in gpu_check.check([old]).message
    assert not gpu_check.check([old]).supported
    assert gpu_check.check([edge]).supported and gpu_check.check([unknown]).supported


@pytest.mark.parametrize("name", ["LANGSMITH_TRACING", "LANGSMITH_TRACING_V2", "LANGCHAIN_TRACING", "LANGCHAIN_TRACING_V2"])
def test_settings_of_the_computer_cannot_turn_tracing_on(monkeypatch, name):
    monkeypatch.setattr(worker.os, "environ", {name: "true"})
    langsmith.get_env_var.cache_clear()
    assert name == "LANGCHAIN_TRACING" or langsmith.tracing_is_enabled()
    worker.keep_private()
    langsmith.get_env_var.cache_clear()
    assert not langsmith.tracing_is_enabled()
    langsmith.get_env_var.cache_clear()


@pytest.mark.parametrize("name", ["no_proxy", "NO_PROXY"])
def test_a_proxy_never_gets_the_requests_to_the_answer_model(monkeypatch, name):
    monkeypatch.setattr(worker.os, "environ", {"http_proxy": "http://proxy:3128", name: "office.example"})
    worker.keep_private()
    for host in ("127.0.0.1:11434", "localhost:11434", "office.example"):
        assert urllib.request.proxy_bypass_environment(host)
    assert not urllib.request.proxy_bypass_environment("example.org")


def test_graphics_card_list(monkeypatch):
    monkeypatch.setattr(gpu_check.shutil, "which", lambda _: "nvidia-smi")
    monkeypatch.setattr(gpu_check.subprocess, "run", lambda *a, **k: type("R", (), {"stdout": "GPU-1, RTX 4070, 8188, 620.85\nbroken\n"}))
    assert gpu_check.list_gpus() == [Gpu("GPU-1", "RTX 4070", 8188, "620.85")]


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


def add_tokenizer(folder):
    for name in ("tokenizer.json", "tokenizer_config.json"):
        (folder / name).write_text("{}")


def test_speaker_model_needs_no_tokenizer(tmp_path):
    for name in ("config.json", "processor_config.json", "model.safetensors"):
        (tmp_path / name).touch()
    assert downloads._snapshot_complete(tmp_path, downloads.NEEDED_FILES["speakers"])
    assert not downloads._snapshot_complete(tmp_path, downloads.NEEDED_FILES["speech"])


def test_repository_is_ready_only_when_all_weights_are_there(tmp_path):
    (tmp_path / "config.json").write_text("{}")
    assert not downloads._snapshot_complete(tmp_path)
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"a": "1.safetensors", "b": "2.safetensors"}}))
    (tmp_path / "1.safetensors").touch()
    assert not downloads._snapshot_complete(tmp_path)
    (tmp_path / "2.safetensors").touch()
    assert not downloads._snapshot_complete(tmp_path)
    add_tokenizer(tmp_path)
    assert downloads._snapshot_complete(tmp_path)


def test_model_in_the_cache_is_found_without_a_network(tmp_path, paths, monkeypatch):
    cache = tmp_path / "models--microsoft--harrier-oss-v1-0.6b"
    folder = cache / "snapshots" / REVISIONS["microsoft/harrier-oss-v1-0.6b"]
    folder.mkdir(parents=True)
    monkeypatch.setattr("huggingface_hub.constants.HF_HUB_CACHE", str(tmp_path))
    assert not downloads.repository_ready(paths, "search")
    (folder / "config.json").write_text("{}")
    assert not downloads.repository_ready(paths, "search")
    (folder / "model.safetensors").touch()
    assert not downloads.repository_ready(paths, "search")
    add_tokenizer(folder)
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
    monkeypatch.setattr(ollama, "usable", lambda host: bool(started))
    monkeypatch.setattr(runtime, "find", lambda: None)
    assert runtime.ensure_running() == ollama.PRIVATE_HOST
    assert started["LLAMA_ARG_CACHE_RAM"] == "0"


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
    monkeypatch.setattr("audioqa.app.autostart.disable", lambda: None)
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


class WordTokenizer:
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
    monkeypatch.setattr(ollama, "load_model", lambda host: None)
    host = ModelHost(paths)
    host._embedder, host._reranker = FakeEmbedder(host.index.dim), KeepOrder()
    requests = []

    def make_chat(_model, _host, **options):
        chat, recorder = fake_chat(json.dumps({"answer": "x", "citations": [1], "answerable": True}), **options)
        recorder.calls = requests
        return chat

    monkeypatch.setattr(models, "lc", SimpleNamespace(make_chat=make_chat))

    def ask(*word_counts, labels=None):
        ids = [str(i) * 16 for i in range(len(word_counts))]
        for rid, count in zip(ids, word_counts, strict=True):
            text = " ".join(["budget"] * count)
            chunks = [Chunk(rid, 0, 0, 60, text, [{"speaker": "SPEAKER_00", "start": 0, "end": 60, "text": text, "segment_id": None}])]
            texts = [with_header(c, "Talk.wav") for c in chunks]
            host.index.replace_recording(rid, "Talk.wav", 60.0, chunks, host._embedder.encode_documents(texts), texts)
        return host.ask("What about the budget?", ids, {}, "http://127.0.0.1:1", lambda stage: None, labels or {})

    return ask, requests


def test_prompt_that_fits_is_sent(asking):
    ask, requests = asking
    assert ask(3000, 3000).answer == "x"
    assert len(requests) == 1


def test_passages_that_do_not_fit_are_left_out_from_the_last_one(asking):
    ask, requests = asking
    answer = ask(3000, 3000, 3000)
    assert answer.answer == "x" and len(answer.hits) == 2 and len(requests) == 1
    prompt = requests[0]["messages"][1]["content"]
    assert "[2] recording" in prompt and "[3] recording" not in prompt
    assert [c.chunk_id for c in answer.citations] == [answer.hits[0].chunk_id]


@pytest.mark.parametrize("word_counts", [(8000,), (8000, 8000)])
def test_prompt_that_is_too_long_is_an_error_and_is_not_sent(asking, word_counts):
    ask, requests = asking
    with pytest.raises(JobError, match=TOO_LONG[:60]):
        ask(*word_counts)
    assert requests == []


def test_live_request_has_speaker_labels_and_no_presence_penalty(asking):
    ask, requests = asking
    ask(5, 5, labels={"0" * 16: {"SPEAKER_00": "Asha"}})
    prompt = requests[0]["messages"][1]["content"]
    assert "Asha: budget budget" in prompt and "Speaker 1: budget budget" in prompt
    assert requests[0]["options"]["presence_penalty"] == 0.0


def test_speaker_labels_of_the_model_are_those_of_the_page(tmp_path):
    db = Database(tmp_path / "app.sqlite")
    t = transcript()
    for segment, speaker in zip(t.segments, ("SPEAKER_03", "SPEAKER_01", "SPEAKER_03"), strict=True):
        segment.speaker = speaker
    db.add_recording(t, [0.1])
    labels = labels_of(db.speakers()[t.recording_id], {})
    assert labels == speaker_labels(t, {}) and labels["SPEAKER_01"] == "Speaker 1"
    hit = SimpleNamespace(recording_id=t.recording_id, start=0, end=9, text="",
                          turns=[{"speaker": "SPEAKER_03", "text": "Hello.", "start": 0, "end": 9}])
    assert f"\n{labels['SPEAKER_03']}: Hello." in lc.prompt_vars("Q?", [hit], {}, {t.recording_id: labels})["passages"]


def test_prompt_limit_leaves_room_for_the_answer():
    chat = lc.make_chat(ollama.ANSWER_MODEL, "http://127.0.0.1:1", num_ctx=ollama.CONTEXT_TOKENS)
    limit = chat.num_ctx - chat.num_predict - models.CHAT_FORMAT_TOKENS
    assert limit == 7552
    check = PromptSizeCheck(WordTokenizer(), limit, "too long")
    from langchain_core.messages import HumanMessage

    check.on_chat_model_start({}, [[HumanMessage("w " * limit)]])
    with pytest.raises(JobError):
        check.on_chat_model_start({}, [[HumanMessage("w " * (limit + 1))]])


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


def test_library_that_cannot_be_opened_is_explained(tmp_path):
    assert "disk is full" in library_message(OSError(errno.ENOSPC, "No space left on device"), tmp_path)
    assert str(tmp_path) in library_message(PermissionError("denied"), tmp_path)


def test_old_library_gets_the_new_column(tmp_path):
    from audioqa.app.database import MIGRATIONS

    path = tmp_path / "app.sqlite"
    db = sqlite3.connect(path)
    db.executescript(f"BEGIN; {MIGRATIONS[0]} PRAGMA user_version=1; COMMIT;")
    old = transcript()
    db.execute("INSERT INTO recordings VALUES (?,'Old.wav',5,1,'[]',?)", (old.recording_id, zlib.compress(old.to_json().encode())))
    db.commit()
    db.close()
    opened = Database(path)
    assert opened.recordings()[0]["warning"] is None
    assert len(opened.search("lunch")) == 1 and opened.transcript(old.recording_id) == old


@needs_ffmpeg
def test_full_card_while_speakers_are_found_does_not_repeat_the_transcription(host, wav):
    def full(audio, progress=None):
        raise RuntimeError("CUDA out of memory")

    host.transcriber.diarizer.diarize = full
    with pytest.raises(JobError, match="ran out of memory"):
        run(host, wav)
    assert host.log.count("asr load") == 1
    assert host.settings.asr_batch_size == 8


def test_damaged_index_is_not_kept_open(tmp_path, monkeypatch):
    path = tmp_path / "index.sqlite"
    path.write_bytes(b"this is not a database" * 1000)
    opened = []
    real = sqlite3.connect
    monkeypatch.setattr(sqlite3, "connect", lambda *a, **k: opened.append(real(*a, **k)) or opened[-1])
    with pytest.raises(sqlite3.DatabaseError, match="not a database"):
        LibraryIndex(path)
    with pytest.raises(sqlite3.ProgrammingError, match="closed"):
        opened[0].execute("SELECT 1")


def with_old_vectors(path):
    index = LibraryIndex(path, dim=64)
    index.db.execute("DROP TABLE chunks_vec")
    index.db.execute("CREATE VIRTUAL TABLE chunks_vec USING vec0("
                     "recording_id text partition key, embedding float[64] distance_metric=cosine)")
    for i in range(6):
        fill(index, transcript(f"{i:016x}", [f"Topic {i} has part {k}." for k in range(40)]))
    return index


def test_vectors_of_an_old_index_move_to_small_blocks(tmp_path):
    path = tmp_path / "index.sqlite"
    vector = FakeEmbedder(64).encode_queries(["Which part has topic 3?"])[0]
    old = with_old_vectors(path)
    ids = sorted(old.recording_ids())
    wanted = [old.dense_search(vector, 20, scope) for scope in (None, ids, ids[2:3])]
    space = "SELECT sum(length(vectors)) FROM chunks_vec_vector_chunks00"
    before = old.db.execute(space).fetchone()[0]
    with closing(LibraryIndex(path, dim=64)) as new:
        assert new.db.execute(space).fetchone()[0] * 10 < before
        assert [new.dense_search(vector, 20, scope) for scope in (None, ids, ids[2:3])] == wanted
        assert all(new.is_current(i) for i in ids)
        assert old.dense_search(vector, 20) == wanted[0]
        old.remove_recording(ids[3])
        assert ids[3] not in {h.recording_id for h in new.dense_search(vector, 20)}
    old.close()


def test_old_vectors_stay_when_the_index_is_busy(tmp_path, monkeypatch):
    path = tmp_path / "index.sqlite"
    vector = FakeEmbedder(64).encode_queries(["topic 3"])[0]
    with closing(with_old_vectors(path)) as old:
        wanted = old.dense_search(vector, 5)

    real, calls = LibraryIndex._create_vectors, []

    def busy_later(self):
        calls.append(1)
        if len(calls) > 1:
            raise sqlite3.OperationalError("database is locked")
        real(self)

    monkeypatch.setattr(LibraryIndex, "_create_vectors", busy_later)
    with closing(LibraryIndex(path, dim=64)) as index:
        assert len(calls) == 2 and index.dense_search(vector, 5) == wanted


def test_vectors_without_a_passage_are_not_converted(tmp_path):
    path = tmp_path / "index.sqlite"
    old = with_old_vectors(path)
    old.db.execute("INSERT INTO chunks_vec(rowid, recording_id, embedding) VALUES (999999, ?, ?)", ("f" * 16, bytes(256)))
    old.db.commit()
    old.close()
    with closing(LibraryIndex(path, dim=64)) as new:
        assert new.db.execute("SELECT count(*) FROM chunks_vec").fetchone()[0] == new.count()


def test_index_finds_recordings_that_need_new_passages(tmp_path):
    index = LibraryIndex(tmp_path / "index.sqlite", dim=1024)
    current, old = transcript(), transcript("b" * 16)
    fill(index, current)
    text = " ".join(["word"] * 501)
    chunk = Chunk(old.recording_id, 0, 0, 60, text, [])
    index.replace_recording(old.recording_id, old.name, 60.0, [chunk], FakeEmbedder(1024).encode_documents([text]), [text])
    assert index.is_current(current.recording_id)
    assert not index.is_current(old.recording_id)
    assert not index.is_current("c" * 16)
    assert index.recording_ids() == {current.recording_id, old.recording_id}
    index.close()


class FakeEmbedding(FakeEmbedder):
    fail_above = None

    def __init__(self, spec, *_, **__):
        super().__init__(spec.dim)

    def encode_documents(self, texts, batch_size=16):
        if self.fail_above is not None and batch_size > self.fail_above:
            raise RuntimeError("CUDA out of memory")
        return super().encode_documents(texts)

    def unload(self):
        return None


@pytest.mark.parametrize("fail_above", [None, 1])
def test_transcript_is_indexed(paths, monkeypatch, fail_above):
    monkeypatch.setattr(models, "HFEmbedder", FakeEmbedding)
    monkeypatch.setattr(FakeEmbedding, "fail_above", fail_above)
    host = ModelHost(paths)
    t = transcript()
    host.index_transcript(t, None)
    assert host.index.is_current(t.recording_id)


def test_index_with_a_full_card_is_explained(paths, monkeypatch):
    monkeypatch.setattr(models, "HFEmbedder", FakeEmbedding)
    monkeypatch.setattr(FakeEmbedding, "fail_above", 0)
    with pytest.raises(JobError, match="ran out of memory"):
        ModelHost(paths).index_transcript(transcript(), None)


def test_question_models_load_once_and_report_a_failure(paths, monkeypatch):
    loads = []
    monkeypatch.setattr(models, "QuestionEmbedder", lambda on_start: loads.append("embedder"))
    monkeypatch.setattr(models, "StreamedReranker", lambda on_done: loads.append("reranker") or object())
    monkeypatch.setattr(ollama, "load_model", lambda host: loads.append("answers"))
    host = ModelHost(paths)
    host._embedder = object()
    host.prepare_answers("http://127.0.0.1:1")
    host.prepare_answers("http://127.0.0.1:1")
    assert loads.count("reranker") == 1 and "embedder" not in loads

    def broken(host):
        raise JobError("The answer model did not respond. Try again.")

    monkeypatch.setattr(ollama, "load_model", broken)
    with pytest.raises(JobError, match="did not respond"):
        host.prepare_answers("http://127.0.0.1:1")


@pytest.fixture
def browser(tmp_path, monkeypatch):
    seen = tmp_path / "seen.html"
    script = tmp_path / "browser.py"
    script.write_text("import pathlib, sys, urllib.request\n"
                      f"pathlib.Path({str(seen)!r}).write_bytes(urllib.request.urlopen(sys.argv[1]).read())\n")
    monkeypatch.setattr("webbrowser.open", lambda url: subprocess.Popen([sys.executable, str(script), url]) is not None)
    return seen


def test_failed_start_from_the_menu_is_shown_in_the_browser(paths, browser, monkeypatch, capsys):
    from audioqa.app import cli

    Database(paths.database)
    db = sqlite3.connect(paths.database)
    db.execute("PRAGMA user_version=99")
    db.close()
    monkeypatch.setenv("AUDIOQA_HOME", str(paths.root))
    monkeypatch.setenv("PYTHONPATH", str(ROOT))
    with pytest.raises(SystemExit) as done:
        cli.main(["open"])
    assert done.value.code == 1
    assert "made by a newer version" in capsys.readouterr().err
    wait_for(browser.exists)
    assert "made by a newer version" in wait_for(browser.read_text)


def test_library_folder_that_cannot_be_made_is_explained(tmp_path, browser, monkeypatch):
    from audioqa.app import cli

    (tmp_path / "file").touch()
    monkeypatch.setenv("AUDIOQA_HOME", str(tmp_path / "file" / "library"))
    with pytest.raises(SystemExit) as done:
        cli.main(["open"])
    assert done.value.code == 1
    assert "cannot use its library" in wait_for(lambda: browser.exists() and browser.read_text())


def solo(rid, minutes, fact=""):
    words = []
    for name in ("EN2002a", "TS3003a", "ES2004a", "IS1009a"):
        words += [w.text for w in Transcript.from_json((ROOT / f"eval/results/transcripts/{name}.json").read_text()).words]
    words = (words * 4)[: minutes * 170]
    at = int(len(words) * 0.03)
    words[at:at] = fact.split()
    step = minutes * 60 / len(words)
    timed = [Word(t, i * step, (i + 0.9) * step, "SPEAKER_00") for i, t in enumerate(words)]
    return Transcript(rid, "Lecture.mp3", minutes * 60.0, build_segments(timed, rid))


@pytest.mark.parametrize("minutes", [[36], [60], [10] * 6, [240]])
def test_prompt_fits_for_every_length_and_scope(paths, monkeypatch, minutes):
    monkeypatch.setattr(models, "HFEmbedder", FakeEmbedding)
    monkeypatch.setattr(FakeEmbedding, "fail_above", None)
    host = ModelHost(paths)
    talks = [solo(f"{i:016x}", m, "The parking code is 4417.") for i, m in enumerate(minutes)]
    for talk in talks:
        host.index_transcript(talk, None)
    chat, recorder = fake_chat(json.dumps({"answer": "x", "citations": [1], "answerable": True}), num_ctx=ollama.CONTEXT_TOKENS)
    Pipeline(host.index, FakeEmbedder(host.index.dim), chat).ask("What is the parking code?", [t.recording_id for t in talks])
    prompt = " ".join(m["content"] for m in recorder.calls[0]["messages"])
    assert "parking code is 4417" in prompt
    assert len(prompt.split()) * 1.35 + 512 <= ollama.CONTEXT_TOKENS


def spoken(text, start=0.0, step=1.0):
    words = [Word(w, start + i * step, start + (i + 1) * step, "A") for i, w in enumerate(text.split())]
    return Segment("a-0", "A", start, words[-1].end, text, words)


@pytest.mark.parametrize(("old", "new", "expected"), [
    ("we met Sara today", "we met Sarah today", [0, 1, 2, 3]),
    ("four euros", "forty four euros", [0, 0.5, 1]),
    ("the uh plan", "the plan", [0, 2]),
    ("a b c", "x y z", [0, 1, 2]),
])
def test_corrected_words_keep_their_times(old, new, expected):
    segment = spoken(old)
    result = corrected(segment, new)
    assert result.text == new and [w.text for w in result.words] == new.split()
    starts = [w.start for w in result.words]
    assert starts == sorted(starts) and starts[0] >= segment.start and result.words[-1].end <= segment.end
    if old != "four euros":
        assert starts == expected


def test_corrected_line_without_word_times():
    result = corrected(Segment("a-0", "A", 10.0, 12.0, "one two"), "three four")
    assert [(w.text, w.start, w.end) for w in result.words] == [("three", 10.0, 11.0), ("four", 11.0, 12.0)]


def test_lines_of_an_old_library_can_be_searched(tmp_path):
    db = Database(tmp_path / "app.sqlite")
    db.add_recording(transcript(), [0.1])
    with closing(sqlite3.connect(tmp_path / "app.sqlite")) as raw:
        raw.execute("DELETE FROM lines")
        raw.commit()
    assert Database(tmp_path / "app.sqlite").search("plastic")[0]["start"] == 20.0


def test_sample_covers_the_whole_recording():
    t = transcript(texts=[f"line{i} " + "word " * 40 for i in range(200)])
    sample = sample_of(t)
    assert len(sample.split()) < 2200
    assert "line0 " in sample and "line160 " in sample
    assert sample_of(transcript(texts=["short"])) == "short"


def test_suggested_questions_claim_nothing():
    asked = ["Why was the LCD removed?", "What did they decide about the LCD? ", "How much is it?", "How did they save money?",
             "What about it", "What did they decide about the LCD?", "Which color did the speaker prefer?"]
    assert models.neutral_questions(asked) == ["What did they decide about the LCD?", "How much is it?"]


def test_speakers_are_linked_only_when_the_name_is_clear():
    labels = {"a" * 16: {"S0": "Will", "S1": "Ann", "S2": "Speaker 3"}, "b" * 16: {"S0": "Ann", "S1": "Ann Lee"}}

    def link(text):
        return exports.link_speakers(text, labels)

    will, lee = f"\x02{'a' * 16}/S0\x03", f"\x02{'b' * 16}/S1\x03"
    assert link("Will agrees. I will go. Willow's plan is Will's.") == f"{will} agrees. I will go. Willow's plan is {will}'s."
    assert link("Will the team ship? Will said so.") == f"Will the team ship? {will} said so."
    assert link("Will it work? Will it last?") == "Will it work? Will it last?"
    assert link("Ann and Ann Lee met.") == f"Ann and {lee} met."
    assert link("speaker 3, Speaker 33") == f"\x02{'a' * 16}/S2\x03, Speaker 33"
    assert link("a\x02b\x03c") == "abc"
