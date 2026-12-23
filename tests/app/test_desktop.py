import asyncio
import os
import shutil
import subprocess
import sys
import threading

import pytest

from audioqa.app import autostart, cli, tray

from app_helpers import wait_for

linux = pytest.mark.skipif(sys.platform != "linux", reason="Linux only")


@pytest.fixture
def config(tmp_path, monkeypatch, paths):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setenv("APPDATA", str(tmp_path / "config"))
    monkeypatch.setenv("AUDIOQA_HOME", str(paths.root))
    return tmp_path / "config"


@pytest.fixture
def systemctl(tmp_path, monkeypatch):
    folder = tmp_path / "bin"
    folder.mkdir()
    calls = tmp_path / "calls"
    calls.touch()

    def make(active, enable=True):
        script = folder / "systemctl"
        script.write_text(f'#!/bin/sh\necho "$*" >> "{calls}"\ncase "$*" in\n*is-active*) exit {0 if active else 3};;\n'
                          f"*enable*) exit {0 if enable else 1};;\nesac\n")
        script.chmod(0o755)
        monkeypatch.setenv("PATH", f"{folder}{os.pathsep}{os.environ['PATH']}")
        return lambda: calls.read_text().splitlines()

    return make


@linux
def test_autostart_uses_a_user_service_where_the_session_has_one(config, systemctl, paths):
    calls = systemctl(active=True)
    autostart.enable(paths)
    unit = (config / "systemd/user/audio-qa.service").read_text()
    assert "WantedBy=graphical-session.target" in unit and '" serve' in unit
    assert f'Environment="AUDIOQA_HOME={paths.root}"' in unit
    assert "--user enable audio-qa.service" in calls()
    assert autostart.enabled() and not (config / "autostart").exists()
    autostart.disable()
    assert not autostart.enabled() and "--user disable audio-qa.service" in calls()


@linux
@pytest.mark.parametrize(("active", "enable"), [(False, True), (True, False)])
def test_autostart_uses_the_folder_elsewhere(config, systemctl, paths, active, enable):
    systemctl(active, enable)
    autostart.switch(paths, True)
    entry = config / "autostart/audio-qa.desktop"
    assert 'audio-qa-app" start' in entry.read_text()
    assert not (config / "systemd/user/audio-qa.service").exists()
    autostart.switch(paths, False)
    assert not autostart.enabled() and not entry.exists()


@linux
def test_autostart_command(config, systemctl, capsys):
    systemctl(active=False)
    for state in ("on", "off"):
        with pytest.raises(SystemExit) as done:
            cli.main(["autostart", state])
        assert done.value.code == 0
        assert capsys.readouterr().out.strip().endswith(state)


@pytest.mark.skipif(sys.platform != "win32", reason="Windows only")
def test_autostart_on_windows(config, paths):
    autostart.enable(paths)
    assert autostart.enabled() and (config / "Microsoft/Windows/Start Menu/Programs/Startup/Audio Q&A.lnk").exists()
    autostart.disable()
    assert not autostart.enabled()


def test_autostart_through_the_page(client, monkeypatch):
    state = {"on": False}
    monkeypatch.setattr(autostart, "enabled", lambda: state["on"])
    monkeypatch.setattr(autostart, "switch", lambda _, on: state.update(on=on))
    assert client.put("/api/autostart", json={"on": True}).status_code == 204
    assert client.get("/api/state").json()["autostart"] is True

    def refused(*_):
        raise PermissionError("read-only")

    monkeypatch.setattr(autostart, "switch", refused)
    assert client.put("/api/autostart", json={"on": False}).status_code == 500


@linux
def test_no_tray_does_not_stop_the_application(paths, monkeypatch):
    monkeypatch.setenv("DBUS_SESSION_BUS_ADDRESS", "unix:path=/nonexistent")
    tray.start(paths, "http://127.0.0.1:1", lambda: None)()


@pytest.fixture
def session_bus(monkeypatch):
    process = subprocess.Popen(["dbus-daemon", "--session", "--print-address", "--nofork"], stdout=subprocess.PIPE, text=True)
    address = process.stdout.readline().strip()
    monkeypatch.setenv("DBUS_SESSION_BUS_ADDRESS", address)
    yield address
    process.terminate()
    process.wait()


class Desktop:
    def __init__(self, address):
        self.address, self.items, self.loop = address, [], asyncio.new_event_loop()
        threading.Thread(target=self.loop.run_forever, daemon=True).start()
        self.bus = self.do(self._connect())

    def do(self, work):
        return asyncio.run_coroutine_threadsafe(work, self.loop).result(10)

    async def _connect(self):
        from dbus_fast.aio import MessageBus

        bus = await MessageBus(bus_address=self.address).connect()
        bus.add_message_handler(self._watch)
        return bus

    def _watch(self, message):
        from dbus_fast import Message

        if message.member != "RegisterStatusNotifierItem":
            return None
        self.items.append(message.body[0])
        return Message.new_method_return(message)

    def own_tray(self, own):
        name = "org.kde.StatusNotifierWatcher"
        self.do(self.bus.request_name(name) if own else self.bus.release_name(name))

    def call(self, path, interface, member, signature="", body=()):
        from dbus_fast import Message

        reply = self.do(self.bus.call(Message(destination=self.items[-1], path=path, interface=interface, member=member,
                                              signature=signature, body=list(body))))
        assert reply.message_type.name == "METHOD_RETURN", reply.body
        return reply.body


@linux
@pytest.mark.skipif(shutil.which("dbus-daemon") is None, reason="dbus-daemon not installed")
def test_tray_icon_and_menu(session_bus, paths, monkeypatch):
    from dbus_fast import Variant

    state, done = {"on": True}, []
    monkeypatch.setattr(autostart, "enabled", lambda: state["on"])
    monkeypatch.setattr(autostart, "switch", lambda _, on: state.update(on=on))
    monkeypatch.setattr("webbrowser.open", lambda url: done.append(url))
    stop = tray.start(paths, "http://127.0.0.1:5", lambda: done.append("quit"))
    desktop = Desktop(session_bus)
    desktop.own_tray(True)
    wait_for(lambda: len(desktop.items) == 1)

    item, menu = "org.kde.StatusNotifierItem", "com.canonical.dbusmenu"
    [values] = desktop.call("/StatusNotifierItem", "org.freedesktop.DBus.Properties", "GetAll", "s", [item])
    [[width, height, pixels]] = values["IconPixmap"].value
    assert len(pixels) == width * height * 4 and values["Status"].value == "Active"
    desktop.call("/StatusNotifierItem", item, "Activate", "ii", [0, 0])

    def entries():
        _, [_, _, children] = desktop.call("/MenuBar", menu, "GetLayout", "iias", [0, -1, []])
        return {c.value[1]["label"].value: c.value for c in children if "label" in c.value[1]}

    def click(label):
        desktop.call("/MenuBar", menu, "Event", "isvu", [entries()[label][0], "clicked", Variant("s", ""), 0])

    assert entries()[tray.AUTOSTART][1]["toggle-state"].value == 1
    click(tray.AUTOSTART)
    assert entries()[tray.AUTOSTART][1]["toggle-state"].value == 0
    click(tray.OPEN)
    click(tray.QUIT)
    wait_for(lambda: done == ["http://127.0.0.1:5", "http://127.0.0.1:5", "quit"])

    desktop.own_tray(False)
    desktop.own_tray(True)
    wait_for(lambda: len(desktop.items) == 2)
    stop()
