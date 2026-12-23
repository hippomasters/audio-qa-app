from __future__ import annotations

from collections.abc import Callable
from importlib import resources

from .tray import AUTOSTART, OPEN, QUIT, Actions


def run(actions: Actions) -> Callable[[], None]:
    import pystray
    from PIL import Image

    with (resources.files("audioqa.app") / "icons" / "audio-qa.ico").open("rb") as f:
        image = Image.open(f)
        image.load()
    menu = pystray.Menu(
        pystray.MenuItem(OPEN, lambda: actions.open(), default=True),
        pystray.MenuItem(AUTOSTART, lambda: actions.toggle_autostart(), checked=lambda _: actions.autostart_enabled()),
        pystray.Menu.SEPARATOR,
        pystray.MenuItem(QUIT, lambda: actions.quit()),
    )
    icon = pystray.Icon("audio-qa", image, "Audio Q&A", menu)
    icon.run_detached()
    return icon.stop
