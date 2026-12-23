from __future__ import annotations

import logging
import os
import shutil
import subprocess
from pathlib import Path

from .paths import Paths
from .shortcut import create_link, program

log = logging.getLogger(__name__)
UNIT = "audio-qa.service"
UNIT_FILE = """[Unit]
Description=Audio Q&A
PartOf=graphical-session.target
After=graphical-session.target

[Service]
Type=exec
{environment}ExecStart="{program}" serve
SuccessExitStatus=3

[Install]
WantedBy=graphical-session.target
"""
ENTRY_FILE = """[Desktop Entry]
Type=Application
Name=Audio Q&A
Exec={environment}"{program}" start
Terminal=false
X-GNOME-Autostart-enabled=true
"""


def _config() -> Path:
    return Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config")


def _entry() -> Path:
    if os.name == "nt":
        return Path(os.environ["APPDATA"]) / "Microsoft/Windows/Start Menu/Programs/Startup/Audio Q&A.lnk"
    return _config() / "autostart" / "audio-qa.desktop"


def _unit() -> Path:
    return _config() / "systemd" / "user" / UNIT


def _systemctl(*args: str) -> bool:
    if not shutil.which("systemctl"):
        return False
    try:
        return subprocess.run(["systemctl", "--user", *args], capture_output=True, timeout=20).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def _own_library(paths: Paths) -> str | None:
    return str(paths.root) if os.environ.get("AUDIOQA_HOME") else None


def enabled() -> bool:
    return _entry().exists() or (os.name != "nt" and _unit().exists())


def enable(paths: Paths) -> None:
    library = _own_library(paths)
    if os.name == "nt":
        create_link(paths, _entry(), "start")
        return
    if _systemctl("is-active", "graphical-session.target"):
        unit = _unit()
        unit.parent.mkdir(parents=True, exist_ok=True)
        environment = f'Environment="AUDIOQA_HOME={library}"\n' if library else ""
        unit.write_text(UNIT_FILE.format(program=program(), environment=environment))
        if _systemctl("daemon-reload") and _systemctl("enable", UNIT):
            _entry().unlink(missing_ok=True)
            return
        log.warning("the user service could not be enabled, the autostart folder is used")
        unit.unlink()
    entry = _entry()
    entry.parent.mkdir(parents=True, exist_ok=True)
    entry.write_text(ENTRY_FILE.format(program=program(), environment=f'env "AUDIOQA_HOME={library}" ' if library else ""))


def disable() -> None:
    _entry().unlink(missing_ok=True)
    if os.name != "nt" and _unit().exists():
        _systemctl("disable", UNIT)
        _unit().unlink(missing_ok=True)
        _systemctl("daemon-reload")


def switch(paths: Paths, on: bool) -> None:
    if on:
        enable(paths)
    else:
        disable()
