from __future__ import annotations

import logging
import os
import webbrowser
from collections.abc import Callable
from dataclasses import dataclass

from . import autostart
from .paths import Paths

log = logging.getLogger(__name__)
OPEN = "Open Audio Q&A"
AUTOSTART = "Start with the computer"
QUIT = "Quit"


@dataclass(frozen=True)
class Actions:
    open: Callable[[], None]
    quit: Callable[[], None]
    autostart_enabled: Callable[[], bool]
    toggle_autostart: Callable[[], None]


def start(paths: Paths, url: str, quit_: Callable[[], None]) -> Callable[[], None]:
    actions = Actions(
        open=lambda: webbrowser.open(url),
        quit=quit_,
        autostart_enabled=autostart.enabled,
        toggle_autostart=lambda: autostart.switch(paths, not autostart.enabled()),
    )
    try:
        if os.name == "nt":
            from .tray_windows import run
        else:
            from .tray_linux import run
        return run(actions)
    except Exception as exc:
        log.warning("no tray icon: %s", exc)
        return lambda: None
