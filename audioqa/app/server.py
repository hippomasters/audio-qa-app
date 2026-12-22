"""HTTP interface for the web page. It listens on this computer only."""

from __future__ import annotations

import logging
import uuid
from collections.abc import AsyncIterable, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, JSONResponse
from fastapi.sse import EventSourceResponse, ServerSentEvent
from pydantic import BaseModel, StringConstraints
from starlette.staticfiles import StaticFiles
from starlette.types import ASGIApp, Receive, Scope, Send

from audioqa.config import Settings
from audioqa.ingest import IngestError, check_extension, safe_filename

from . import __version__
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
        return b"public, max-age=31536000, immutable"  # the build puts a hash of the content in the name
    if path.startswith("/api/"):
        return b"no-store"  # recordings and answers stay out of the browser cache
    return b"no-cache"


class LocalOnly:
    """Refuse requests from other web sites: a page on the internet can also send requests to localhost."""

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


class SpeakerName(BaseModel):
    name: Annotated[str, StringConstraints(strip_whitespace=True, max_length=60)]


class NewQuestion(BaseModel):
    question: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=1000)]
    recording_ids: list[str]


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
        return {"version": __version__, "gpu": engine.gpu.to_dict(), "logs": str(engine.paths.logs), **engine.snapshot}

    @app.get("/api/events", response_class=EventSourceResponse)
    async def events() -> AsyncIterable[ServerSentEvent]:
        if bus.listeners == 0:
            engine.prepare()
        yield ServerSentEvent(data={"type": "hello"})
        async for event in bus.stream():
            yield ServerSentEvent(data=event)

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

    # ---- library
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
                "segments": [{"speaker": s.speaker, "start": s.start, "end": s.end, "text": s.text} for s in transcript.segments]}

    @app.put("/api/recordings/{recording_id}/speakers/{speaker}", status_code=204)
    def rename_speaker(recording_id: str, speaker: str, body: SpeakerName) -> None:
        recording_or_404(recording_id)
        if speaker not in db.transcript(recording_id).speakers:
            raise HTTPException(404, "This speaker is not in the recording.")
        db.set_speaker_name(recording_id, speaker, body.name)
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

    # ---- questions
    @app.get("/api/recordings/{recording_id}/questions")
    def questions(recording_id: str) -> list[dict]:
        recording_or_404(recording_id)
        return db.questions(recording_id)

    @app.post("/api/recordings/{recording_id}/questions", status_code=201)
    def ask(recording_id: str, body: NewQuestion) -> dict:
        recording_or_404(recording_id)
        scope = list(dict.fromkeys(body.recording_ids)) or [recording_id]
        for other in scope:
            recording_or_404(other)
        return {"id": engine.add_question(recording_id, body.question, scope)}

    @app.delete("/api/questions/{question_id}", status_code=204)
    def remove_question(question_id: str) -> None:
        engine.remove_question(question_id)

    if STATIC.is_dir():
        app.mount("/", StaticFiles(directory=STATIC, html=True))
    return app
