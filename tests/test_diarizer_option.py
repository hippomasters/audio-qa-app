import pytest

from audioqa.baselines import PyannoteDiarizer
from audioqa.config import Settings
from audioqa.diarize import NemotronDiarizer, build_diarizer


def test_default_is_nemotron():
    assert isinstance(build_diarizer(Settings(diarizer="nemotron")), NemotronDiarizer)


def test_pyannote_option():
    assert isinstance(build_diarizer(Settings(diarizer="Pyannote")), PyannoteDiarizer)


def test_env_override(monkeypatch):
    monkeypatch.setenv("AUDIOQA_DIARIZER", "pyannote")
    assert Settings().diarizer == "pyannote"


def test_unknown_name_fails():
    with pytest.raises(ValueError):
        build_diarizer(Settings(diarizer="other"))
