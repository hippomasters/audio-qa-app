"""The entry in the applications menu (Linux) or the Start menu (Windows)."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from importlib import resources
from pathlib import Path

from .paths import Paths

NAME = "Audio Q&A"
DESKTOP_ENTRY = """[Desktop Entry]
Type=Application
Name=Audio Q&A
Comment=Ask questions about your recordings
Exec="{program}" open
Icon={icon}
Terminal=false
Categories=AudioVideo;Audio;Office;
Keywords=transcript;meeting;recording;audio;
"""


def program() -> Path:
    """The start program without a console window. It is next to the Python program of this installation."""
    folder = Path(sys.executable).parent
    return folder / ("audio-qa-app.exe" if os.name == "nt" else "audio-qa-app")


def _linux_entry() -> Path:
    data = Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local/share")
    return data / "applications" / "audio-qa.desktop"


def _windows_link() -> Path:
    return Path(os.environ["APPDATA"]) / "Microsoft/Windows/Start Menu/Programs" / f"{NAME}.lnk"


def _copy_icon(paths: Paths, name: str) -> Path:
    target = paths.root / name
    with resources.as_file(resources.files("audioqa.app") / "icons" / name) as source:
        shutil.copyfile(source, target)
    return target


def _quoted(value: Path) -> str:
    return "'" + str(value).replace("'", "''") + "'"


def install(paths: Paths) -> Path:
    paths.create()
    if os.name == "nt":
        link, icon = _windows_link(), _copy_icon(paths, "audio-qa.ico")
        script = (f"$s=(New-Object -ComObject WScript.Shell).CreateShortcut({_quoted(link)});$s.TargetPath={_quoted(program())};"
                  f"$s.Arguments='open';$s.IconLocation={_quoted(icon)};$s.Save()")
        subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command", script], check=True, capture_output=True)
        return link
    entry, icon = _linux_entry(), _copy_icon(paths, "audio-qa.svg")
    entry.parent.mkdir(parents=True, exist_ok=True)
    entry.write_text(DESKTOP_ENTRY.format(program=program(), icon=icon))
    if update := shutil.which("update-desktop-database"):
        subprocess.run([update, str(entry.parent)], check=False, capture_output=True)
    return entry


def remove() -> None:
    (_windows_link() if os.name == "nt" else _linux_entry()).unlink(missing_ok=True)
