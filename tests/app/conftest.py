import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent.parent))

from fastapi.testclient import TestClient

from audioqa.app.database import Database
from audioqa.app.engine import Engine
from audioqa.app.events import EventBus
from audioqa.app.paths import Paths
from audioqa.app.server import create_app

import fake_models
from app_helpers import PORT


@pytest.fixture
def paths(tmp_path):
    p = Paths(tmp_path / "library")
    p.create()
    return p


@pytest.fixture
def make_engine(paths):
    def make(**options):
        options = {"find_missing": lambda: [], "gpu": fake_models.GPU, "runtime": fake_models.FakeRuntime(), "suggest": False, **options}
        return Engine(paths, Database(paths.database), EventBus(), fake_models.models_main, fake_models.download_main, **options)

    return make


@pytest.fixture
def client(make_engine):
    with TestClient(create_app(make_engine(), PORT, "test", lambda: None), base_url=f"http://127.0.0.1:{PORT}") as c:
        yield c


@pytest.fixture
def tone(tmp_path):
    from conftest_tone import write_tone

    def make(seconds=6.0, frequency=440):
        return write_tone(tmp_path / f"{seconds}-{frequency}.wav", seconds, frequency).read_bytes()

    return make
