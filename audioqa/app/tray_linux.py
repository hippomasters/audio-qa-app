from __future__ import annotations

import asyncio
import logging
import os
import threading
from collections.abc import Callable
from importlib import resources

from dbus_fast import BusType, Message, MessageType, PropertyAccess, Variant
from dbus_fast.aio import MessageBus
from dbus_fast.service import ServiceInterface, dbus_method, dbus_property, dbus_signal

from .tray import AUTOSTART, OPEN, QUIT, Actions

log = logging.getLogger(__name__)
WATCHER = "org.kde.StatusNotifierWatcher"
ICON_SIZE = 48
READ = PropertyAccess.READ
START_TIMEOUT_S = 10
OPEN_ID, AUTOSTART_ID, SEPARATOR_ID, QUIT_ID = 1, 2, 3, 4


class TrayItem(ServiceInterface):
    def __init__(self, actions: Actions, pixels: bytes):
        super().__init__("org.kde.StatusNotifierItem")
        self._actions, self._icon = actions, [[ICON_SIZE, ICON_SIZE, pixels]]

    @dbus_property(access=READ)
    def Category(self) -> "s":
        return "ApplicationStatus"

    @dbus_property(access=READ)
    def Id(self) -> "s":
        return "audio-qa"

    @dbus_property(access=READ)
    def Title(self) -> "s":
        return "Audio Q&A"

    @dbus_property(access=READ)
    def Status(self) -> "s":
        return "Active"

    @dbus_property(access=READ)
    def IconName(self) -> "s":
        return ""

    @dbus_property(access=READ)
    def IconPixmap(self) -> "a(iiay)":
        return self._icon

    @dbus_property(access=READ)
    def ToolTip(self) -> "(sa(iiay)ss)":
        return ["", [], "Audio Q&A", ""]

    @dbus_property(access=READ)
    def ItemIsMenu(self) -> "b":
        return False

    @dbus_property(access=READ)
    def Menu(self) -> "o":
        return "/MenuBar"

    @dbus_method()
    def Activate(self, x: "i", y: "i"):
        self._actions.open()

    @dbus_method()
    def SecondaryActivate(self, x: "i", y: "i"):
        self._actions.open()

    @dbus_method()
    def Scroll(self, delta: "i", orientation: "s"):
        return


class TrayMenu(ServiceInterface):
    def __init__(self, actions: Actions):
        super().__init__("com.canonical.dbusmenu")
        self._actions, self._revision = actions, 1

    def _properties(self, item: int) -> dict[str, Variant]:
        if item == SEPARATOR_ID:
            return {"type": Variant("s", "separator")}
        if item == AUTOSTART_ID:
            return {"label": Variant("s", AUTOSTART), "toggle-type": Variant("s", "checkmark"),
                    "toggle-state": Variant("i", int(self._actions.autostart_enabled()))}
        labels = {OPEN_ID: OPEN, QUIT_ID: QUIT}
        return {"label": Variant("s", labels[item])} if item in labels else {"children-display": Variant("s", "submenu")}

    def _run(self, item: int, event: str) -> None:
        if event != "clicked":
            return
        if item == OPEN_ID:
            self._actions.open()
        elif item == QUIT_ID:
            self._actions.quit()
        elif item == AUTOSTART_ID:
            self._actions.toggle_autostart()
            self._revision += 1
            self.LayoutUpdated()

    @dbus_property(access=READ)
    def Version(self) -> "u":
        return 3

    @dbus_property(access=READ)
    def TextDirection(self) -> "s":
        return "ltr"

    @dbus_property(access=READ)
    def Status(self) -> "s":
        return "normal"

    @dbus_property(access=READ)
    def IconThemePath(self) -> "as":
        return []

    @dbus_method()
    def GetLayout(self, parent: "i", depth: "i", names: "as") -> "u(ia{sv}av)":
        children = [Variant("(ia{sv}av)", [i, self._properties(i), []]) for i in (OPEN_ID, AUTOSTART_ID, SEPARATOR_ID, QUIT_ID)]
        return [self._revision, [parent, self._properties(parent), children if parent == 0 and depth != 0 else []]]

    @dbus_method()
    def GetGroupProperties(self, ids: "ai", names: "as") -> "a(ia{sv})":
        return [[i, self._properties(i)] for i in ids or (0, OPEN_ID, AUTOSTART_ID, SEPARATOR_ID, QUIT_ID)]

    @dbus_method()
    def GetProperty(self, item: "i", name: "s") -> "v":
        return self._properties(item).get(name, Variant("s", ""))

    @dbus_method()
    def Event(self, item: "i", event: "s", data: "v", time: "u"):
        self._run(item, event)

    @dbus_method()
    def EventGroup(self, events: "a(isvu)") -> "ai":
        for item, event, _data, _time in events:
            self._run(item, event)
        return []

    @dbus_method()
    def AboutToShow(self, item: "i") -> "b":
        self._revision += 1
        return True

    @dbus_method()
    def AboutToShowGroup(self, ids: "ai") -> "aiai":
        self._revision += 1
        return [ids, []]

    @dbus_signal()
    def LayoutUpdated(self) -> "ui":
        return [self._revision, 0]


async def _call(bus: MessageBus, destination: str, path: str, interface: str, member: str, signature: str, body: list) -> bool:
    reply = await bus.call(Message(destination=destination, path=path, interface=interface, member=member, signature=signature, body=body))
    return reply is not None and reply.message_type is not MessageType.ERROR


async def _serve(actions: Actions, pixels: bytes, ready: Callable[[Callable[[], None]], None]) -> None:
    bus = await MessageBus(bus_type=BusType.SESSION).connect()
    name = f"org.kde.StatusNotifierItem-{os.getpid()}-1"
    bus.export("/StatusNotifierItem", TrayItem(actions, pixels))
    bus.export("/MenuBar", TrayMenu(actions))
    await bus.request_name(name)
    tasks: set[asyncio.Task] = set()

    async def register() -> None:
        if not await _call(bus, WATCHER, "/StatusNotifierWatcher", WATCHER, "RegisterStatusNotifierItem", "s", [name]):
            log.info("no tray on this desktop yet")

    def on_message(message: Message) -> None:
        if message.member == "NameOwnerChanged" and message.body[0] == WATCHER and message.body[2]:
            task = asyncio.ensure_future(register())
            tasks.add(task)
            task.add_done_callback(tasks.discard)

    bus.add_message_handler(on_message)
    rule = f"type='signal',sender='org.freedesktop.DBus',member='NameOwnerChanged',arg0='{WATCHER}'"
    await _call(bus, "org.freedesktop.DBus", "/org/freedesktop/DBus", "org.freedesktop.DBus", "AddMatch", "s", [rule])
    await register()
    loop = asyncio.get_running_loop()
    ready(lambda: loop.call_soon_threadsafe(bus.disconnect))
    await bus.wait_for_disconnect()


def run(actions: Actions) -> Callable[[], None]:
    pixels = (resources.files("audioqa.app") / "icons" / "tray.argb").read_bytes()
    started = threading.Event()
    result: list[Callable[[], None] | Exception] = []

    def finish(value: Callable[[], None] | Exception) -> None:
        result.append(value)
        started.set()

    def work() -> None:
        try:
            asyncio.run(_serve(actions, pixels, finish))
        except Exception as exc:
            finish(exc)

    threading.Thread(target=work, name="tray", daemon=True).start()
    if not started.wait(START_TIMEOUT_S):
        raise TimeoutError("the session bus does not answer")
    if isinstance(result[0], Exception):
        raise result[0]
    return result[0]
