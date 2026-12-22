"""Where the application keeps its files. ``AUDIOQA_HOME`` moves everything to another directory."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import platformdirs


@dataclass(frozen=True)
class Paths:
    root: Path

    @classmethod
    def default(cls) -> Paths:
        override = os.environ.get("AUDIOQA_HOME")
        root = Path(override).expanduser() if override else Path(platformdirs.user_data_dir("audio-qa", appauthor=False))
        return cls(root.resolve())

    @property
    def database(self) -> Path:
        return self.root / "app.sqlite"

    @property
    def index(self) -> Path:
        return self.root / "index.sqlite"

    @property
    def media(self) -> Path:
        """``Settings.cache_dir`` of the pipeline: ingest writes ``wav/<recording id>.wav`` below it."""
        return self.root / "media"

    @property
    def uploads(self) -> Path:
        return self.root / "uploads"

    @property
    def ollama(self) -> Path:
        return self.root / "ollama"

    @property
    def logs(self) -> Path:
        return self.root / "logs"

    @property
    def state(self) -> Path:
        """Small run-time files: instance lock, address of the running server, download markers."""
        return self.root / "state"

    def audio(self, recording_id: str) -> Path:
        return self.media / "wav" / f"{recording_id}.wav"

    def create(self) -> None:
        for d in (self.root, self.media, self.uploads, self.logs, self.state):
            d.mkdir(parents=True, exist_ok=True)
        if os.name == "posix":
            self.root.chmod(0o700)
