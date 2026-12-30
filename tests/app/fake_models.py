import json
import os
import time
from pathlib import Path

from audioqa.app import worker
from audioqa.app.gpu_check import GpuStatus
from audioqa.app.index import CHUNKER, LibraryIndex
from audioqa.app.models import loudness_peaks
from audioqa.app.paths import Paths
from audioqa.config import Settings
from audioqa.ingest import ingest, read_wav
from audioqa.pipeline import Pipeline
from audioqa.retrieval import CHUNKERS, with_header
from audioqa.retrieval.embed import FakeEmbedder
from audioqa.transcript import Segment, Transcript, Word

GPU = GpuStatus(True, "Test card", 8188, None)
SCRIPT = [
    ("SPEAKER_00", "Okay, so just to go over what we agreed in the last meeting."),
    ("SPEAKER_01", "The prototype gave us more insight into the ergonomics of the design."),
    ("SPEAKER_00", "Slight problem, we were four euros over budget for what we were hoping to do."),
    ("SPEAKER_00", "Changing it to plastic and a solid unit with a single curved design brings us back under the costs."),
    ("SPEAKER_01", "It will not be as comfortable in the hand."),
    ("SPEAKER_00", "It is very much about making concessions, unfortunately."),
]


def timed(text, speaker, start, end):
    words = text.split()
    step = (end - start) / len(words)
    return [Word(w, start + i * step, start + (i + 1) * step, speaker) for i, w in enumerate(words)]


class FakeHost:
    def __init__(self, paths: Paths):
        self.settings = Settings(cache_dir=paths.media)
        self.index = LibraryIndex(paths.index)
        self.broken = False
        self.asked = set()

    def prepare_answers(self, host):
        time.sleep(float(os.environ.get("FAKE_PREPARE_S", 0)))

    def transcribe(self, path, name, host, progress, on_audio):
        progress("ingest", 0.0)
        recording = ingest(path, self.settings, name)
        if not on_audio(recording.id, recording.duration_s):
            return None
        if "slow" in name:
            progress("asr", 0.25)
            time.sleep(60)
        if "crash" in name:
            os._exit(3)
        if "killed" in name:
            os.kill(os.getpid(), 9)
        if "driver" in name and not self.broken:
            self.broken = True
        if self.broken:
            raise RuntimeError("CUDA error: unknown error")
        for stage in ("load", "asr", "diarize", "align", "index"):
            progress(stage, 0.0)
            time.sleep(0.05)
            progress(stage, 1.0)
        step = recording.duration_s / len(SCRIPT)
        segments = [Segment(f"{recording.id}-{i:05d}", s, i * step, (i + 0.9) * step, t, timed(t, s, i * step, (i + 0.9) * step))
                    for i, (s, t) in enumerate(SCRIPT)]
        transcript = Transcript(recording.id, recording.name, recording.duration_s, segments)
        self._add_to_index(transcript)
        return transcript, loudness_peaks(read_wav(recording.wav_path)[0]), recording.warning

    def _add_to_index(self, transcript):
        chunks = CHUNKERS[CHUNKER](transcript.segments, transcript.recording_id)
        texts = [with_header(c, transcript.name) for c in chunks]
        self.index.replace_recording(transcript.recording_id, transcript.name, transcript.duration_s, chunks,
                                     FakeEmbedder(self.index.dim).encode_documents(texts), texts)

    def index_transcript(self, transcript, host):
        self._add_to_index(transcript)

    def suggest(self, text, count, host):
        return ["Why did the team change the case to plastic?", "Which TV company is the buyer?", "How many euros over budget were they?"]

    def ask(self, question, recording_ids, names, host, stage, labels=None):
        from fake_chat import fake_chat

        for name in ("load", "search", "write"):
            stage(name)
        if "slow" in question:
            time.sleep(60)
        reply = {"answer": "They changed it to plastic and a solid unit with a single curved design.", "citations": [1], "answerable": True}
        if "Who said" in question:
            reply = {**reply, "answer": "Speaker 1 said it was four euros over budget. Speaker 2 did not agree."}
        if "TV company" in question:
            reply = {"answer": "", "citations": [], "answerable": False}
        if "unsupported" in question:
            reply = {**reply, "citations": [99]}
        unusable = "unusable" in question and question not in self.asked
        if "once" in question:
            self.asked.add(question)
        text = "no json" if unusable else json.dumps(reply)
        (self.settings.cache_dir / "labels.json").write_text(json.dumps(labels), encoding="utf-8")
        chat, recorder = fake_chat(text)
        answer = Pipeline(self.index, FakeEmbedder(self.index.dim), chat, names=names, labels=labels).ask(question, recording_ids)
        if recorder.calls:
            (self.settings.cache_dir / "prompt.txt").write_text(recorder.calls[0]["messages"][1]["content"], encoding="utf-8")
        return answer


def models_main(pipe, root, gpu_uuid):
    host = FakeHost(Paths(Path(root)))

    def run(job):
        if job["type"] == "exit":
            os._exit(1)
        return worker.run_model_job(host, job, pipe)

    worker.serve(pipe, run, Path(root))


def download_main(pipe, root, gpu_uuid):
    def run(job):
        if job["item"] == "ranking":
            raise worker.JobError("The download stopped.")
        for part in range(1, 6):
            pipe.send({"type": "progress", "done": part * job["size"] // 5, "total": job["size"]})
            time.sleep(0.05 + float(os.environ.get("FAKE_DOWNLOAD_S", 0)))
        (Path(root) / "state" / f"{job['item']}.fake").touch()
        return {}

    worker.serve(pipe, run, Path(root))


class FakeRuntime:
    def __init__(self):
        self.stops = 0

    def find(self):
        return "http://127.0.0.1:1"

    def ensure_running(self):
        return "http://127.0.0.1:1"

    def for_answers(self):
        return self.ensure_running()

    def release(self):
        pass

    def stop(self):
        self.stops += 1
