from __future__ import annotations

import logging
import subprocess
import uuid
from collections.abc import AsyncIterable, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Literal
from urllib.parse import quote

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.sse import EventSourceResponse, ServerSentEvent
from pydantic import BaseModel, Field, StringConstraints
from starlette.staticfiles import StaticFiles
from starlette.types import ASGIApp, Receive, Scope, Send

from audioqa.config import Settings
from audioqa.ingest import IngestError, check_extension, safe_filename

from . import __version__, autostart, exports
from .engine import Engine

log = logging.getLogger(__name__)
STATIC = Path(__file__).parent / "static"
LOCAL_NAMES = ("127.0.0.1", "localhost")
WRONG_TYPE = "Audio Q&A cannot read this type of file. Use an audio or video file, for example MP3, WAV, M4A or MP4."
SECURITY_HEADERS = [
    (b"content-security-policy", b"default-src 'self'; img-src 'self' data:; style-src 'self' 'unsafe-inline'; "
                                 b"frame-ancestors 'none'; base-uri 'none'; form-action 'none'"),
    (b"x-content-type-options", b"nosniff"),
    (b"referrer-policy", b"no-referrer"),
    (b"cross-origin-resource-policy", b"same-origin"),
]


def cache_rule(path: str) -> bytes:
    if path.startswith("/assets/"):
        return b"public, max-age=31536000, immutable"
    if path.startswith("/api/"):
        return b"no-store"
    return b"no-cache"


class LocalOnly:
    def __init__(self, app: ASGIApp, port: int):
        self.app = app
        self.hosts = {f"{name}:{port}" for name in LOCAL_NAMES}

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        headers = {k.decode("latin-1"): v.decode("latin-1") for k, v in scope["headers"]}
        host = headers.get("host", "")
        origin = headers.get("origin")
        page = scope["method"] == "GET" and headers.get("sec-fetch-mode") == "navigate" and not scope["path"].startswith("/api/")
        foreign = headers.get("sec-fetch-site", "same-origin") not in ("same-origin", "none") and not page
        if host not in self.hosts or (origin is not None and origin != f"http://{host}") or foreign:
            await JSONResponse({"detail": "This address only accepts requests from Audio Q&A."}, 403)(scope, receive, send)
            return

        async def send_with_headers(message) -> None:
            if message["type"] == "http.response.start":
                message["headers"] = [*message["headers"], *SECURITY_HEADERS, (b"cache-control", cache_rule(scope["path"]))]
            await send(message)

        await self.app(scope, receive, send_with_headers)


class Autostart(BaseModel):
    on: bool


class RecordingName(BaseModel):
    name: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=120)]


class LineText(BaseModel):
    text: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=5000)]


class Clip(BaseModel):
    recording_id: str
    start: float = Field(ge=0)
    end: float = Field(ge=0)


class NewNote(BaseModel):
    question: Annotated[str, StringConstraints(max_length=1000)] | None = None
    speaker: Annotated[str, StringConstraints(max_length=60)] | None = None
    text: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=20000)]
    clips: list[Clip] = Field(max_length=50)


class SpeakerName(BaseModel):
    name: Annotated[str, StringConstraints(strip_whitespace=True, max_length=60)]


class NewQuestion(BaseModel):
    question: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=1000)]
    recording_ids: list[str]


def download(data: bytes, name: str, media_type: str) -> Response:
    return Response(data, media_type=media_type, headers={"content-disposition": f"attachment; filename*=UTF-8''{quote(name)}"})


def create_app(engine: Engine, port: int, instance: str, quit_: Callable[[], None]) -> FastAPI:
    db, bus = engine.db, engine.bus
    settings = Settings()

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        engine.start()
        yield
        await run_in_threadpool(engine.stop)

    app = FastAPI(title="Audio Q&A", version=__version__, lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
    app.add_middleware(LocalOnly, port=port)

    def recording_or_404(recording_id: str) -> dict:
        recording = db.recording(recording_id)
        if recording is None:
            raise HTTPException(404, "This recording is not in the library.")
        return recording

    @app.get("/api/health")
    def health() -> dict:
        return {"app": "audio-qa", "version": __version__, "instance": instance}

    @app.get("/api/state")
    def state() -> dict:
        return {"version": __version__, "gpu": engine.gpu.to_dict(), "logs": str(engine.paths.logs),
                "autostart": autostart.enabled(), **engine.snapshot}

    @app.get("/api/events", response_class=EventSourceResponse)
    async def events() -> AsyncIterable[ServerSentEvent]:
        if bus.listeners == 0:
            engine.prepare()
        yield ServerSentEvent(data={"type": "hello"})
        async for event in bus.stream():
            yield ServerSentEvent(data=event)

    @app.put("/api/autostart", status_code=204)
    def set_autostart(body: Autostart) -> None:
        try:
            autostart.switch(engine.paths, body.on)
        except (OSError, subprocess.SubprocessError) as exc:
            log.exception("could not change the autostart")
            raise HTTPException(500, "The setting could not be changed. The log file has the details.") from exc

    @app.post("/api/setup", status_code=202)
    def start_setup() -> None:
        engine.start_setup()

    @app.delete("/api/setup", status_code=204)
    def cancel_setup() -> None:
        engine.cancel_setup()

    @app.post("/api/quit", status_code=202)
    def quit_application() -> None:
        bus.close()
        quit_()

    @app.get("/api/library")
    def library() -> dict:
        return {"recordings": db.recordings(), "imports": db.imports()}

    @app.post("/api/imports", status_code=201)
    async def add_import(request: Request, name: Annotated[str, Query(max_length=1000)]) -> dict:
        safe = safe_filename(name)
        try:
            extension = check_extension(safe)
        except IngestError as exc:
            raise HTTPException(415, WRONG_TYPE) from exc
        limit = settings.max_upload_bytes
        too_large = HTTPException(413, f"The file is larger than {settings.max_upload_mb / 1024:g} GB.")
        if int(request.headers.get("content-length") or 0) > limit:
            raise too_large
        path = engine.paths.uploads / f"{uuid.uuid4().hex}{extension}"
        complete = False
        try:
            size = 0
            with open(path, "wb") as f:
                async for block in request.stream():
                    size += len(block)
                    if size > limit:
                        raise too_large
                    await run_in_threadpool(f.write, block)
            if size == 0:
                raise HTTPException(422, "The file is empty.")
            import_id = await run_in_threadpool(engine.add_import, safe, path)
            complete = True
        except OSError as exc:
            log.exception("upload failed")
            raise HTTPException(507, "The file could not be saved. Check the free disk space.") from exc
        finally:
            if not complete:
                path.unlink(missing_ok=True)
        return {"id": import_id}

    @app.post("/api/imports/{import_id}/retry", status_code=202)
    def retry_import(import_id: str) -> None:
        engine.retry_import(import_id)

    @app.delete("/api/imports/{import_id}", status_code=204)
    def remove_import(import_id: str) -> None:
        engine.remove_import(import_id)

    @app.get("/api/recordings/{recording_id}")
    def recording(recording_id: str) -> dict:
        found = recording_or_404(recording_id)
        transcript = db.transcript(recording_id)
        names = db.speaker_names(recording_id)
        return {**found, "speakers": [{"id": s, "name": names.get(s)} for s in sorted(transcript.speakers)],
                "segments": [{"speaker": s.speaker, "start": s.start, "end": s.end, "text": s.text,
                              "words": [[w.text, w.start, w.end] for w in s.words]} for s in transcript.segments],
                "suggestions": db.suggestions(recording_id)}

    @app.patch("/api/recordings/{recording_id}", status_code=204)
    def rename_recording(recording_id: str, body: RecordingName) -> None:
        recording_or_404(recording_id)
        db.rename_recording(recording_id, body.name)
        bus.publish({"type": "library"})
        bus.publish({"type": "recording", "recording_id": recording_id})

    @app.put("/api/recordings/{recording_id}/lines/{position}", status_code=204)
    def correct_line(recording_id: str, position: int, body: LineText) -> None:
        recording_or_404(recording_id)
        if not engine.correct_line(recording_id, position, body.text):
            raise HTTPException(404, "This line is not in the transcript.")

    @app.get("/api/recordings/{recording_id}/export")
    def export(recording_id: str, kind: Literal["txt", "srt", "md"]) -> Response:
        found = recording_or_404(recording_id)
        text = exports.export(kind, found["name"], db.transcript(recording_id), db.speaker_names(recording_id), notes(recording_id))
        return download(text.encode(), f"{Path(found['name']).stem}.{kind}", f"{exports.FORMATS[kind]}; charset=utf-8")

    @app.get("/api/recordings/{recording_id}/clip")
    def clip(recording_id: str, start: Annotated[float, Query(ge=0)], end: Annotated[float, Query(ge=0)]) -> Response:
        found = recording_or_404(recording_id)
        path = engine.paths.audio(recording_id)
        if not path.is_file():
            raise HTTPException(404, "The audio of this recording is missing.")
        at = exports.fmt_time(start).replace(":", ".")
        return download(exports.clip(path, start, end), f"{Path(found['name']).stem} {at}.wav", "audio/wav")

    @app.get("/api/recordings/{recording_id}/notes")
    def notes(recording_id: str) -> list[dict]:
        recording_or_404(recording_id)
        return exports.show_speakers(db, db.notes(recording_id), "question", "text")

    @app.post("/api/recordings/{recording_id}/notes", status_code=201)
    def add_note(recording_id: str, body: NewNote) -> dict:
        recording_or_404(recording_id)
        question, text = body.question, body.text.translate(exports.LINK_MARKS)
        if question:
            labels = exports.library_labels(db, {c.recording_id for c in body.clips} or {recording_id})
            question, text = exports.link_speakers(question, labels), exports.link_speakers(text, labels)
        note_id = db.add_note(recording_id, question, body.speaker, text, [c.model_dump() for c in body.clips])
        bus.publish({"type": "notes", "recording_id": recording_id})
        return {"id": note_id}

    @app.delete("/api/notes/{note_id}", status_code=204)
    def delete_note(note_id: str) -> None:
        if recording_id := db.delete_note(note_id):
            bus.publish({"type": "notes", "recording_id": recording_id})

    @app.get("/api/search")
    def search(q: Annotated[str, Query(max_length=200)]) -> list[dict]:
        found = db.search(q)
        labels = exports.library_labels(db, {hit["recording_id"] for hit in found})
        for hit in found:
            hit["speaker_name"] = labels[hit["recording_id"]].get(hit["speaker"], "Speaker")
        return found

    @app.put("/api/recordings/{recording_id}/speakers/{speaker}", status_code=204)
    def rename_speaker(recording_id: str, speaker: str, body: SpeakerName) -> None:
        recording_or_404(recording_id)
        if speaker not in db.transcript(recording_id).speakers:
            raise HTTPException(404, "This speaker is not in the recording.")
        db.set_speaker_name(recording_id, speaker, body.name)
        bus.publish({"type": "library"})
        bus.publish({"type": "recording", "recording_id": recording_id})

    @app.delete("/api/recordings/{recording_id}", status_code=204)
    def delete_recording(recording_id: str) -> None:
        recording_or_404(recording_id)
        engine.delete_recording(recording_id)

    @app.get("/api/recordings/{recording_id}/audio")
    def audio(recording_id: str) -> FileResponse:
        recording_or_404(recording_id)
        path = engine.paths.audio(recording_id)
        if not path.is_file():
            raise HTTPException(404, "The audio of this recording is missing.")
        return FileResponse(path, media_type="audio/wav")

    @app.get("/api/recordings/{recording_id}/questions")
    def questions(recording_id: str) -> list[dict]:
        recording_or_404(recording_id)
        found, unnamed = exports.show_speakers(db, db.questions(recording_id), "question", "answer"), []
        for question in found:
            cited = {c["recording_id"] for c in question["citations"]}
            if question["outcome"] == "answered" and len(cited) == 1 and exports.UNNAMED.search(question["answer"]):
                unnamed.append((question, cited.pop()))
        labels = exports.library_labels(db, {rid for _, rid in unnamed})
        for question, rid in unnamed:
            question["answer"] = exports.with_names(question["answer"], labels[rid])
        return found

    @app.post("/api/recordings/{recording_id}/questions", status_code=201)
    def ask(recording_id: str, body: NewQuestion) -> dict:
        recording_or_404(recording_id)
        scope = list(dict.fromkeys(body.recording_ids)) or [recording_id]
        for other in scope:
            recording_or_404(other)
        return {"id": engine.add_question(recording_id, body.question, scope)}

    @app.post("/api/questions/{question_id}/retry", status_code=202)
    def retry_question(question_id: str) -> None:
        engine.retry_question(question_id)

    @app.delete("/api/questions/{question_id}", status_code=204)
    def remove_question(question_id: str) -> None:
        engine.remove_question(question_id)

    if STATIC.is_dir():
        app.mount("/", StaticFiles(directory=STATIC, html=True))
    return app
