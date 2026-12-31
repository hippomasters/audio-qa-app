import functools
import http.server
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
WINDOWS = os.name == "nt"


def fake_card(folder: Path, memory: int, driver: str = "620.85") -> None:
    if WINDOWS:
        (folder / "nvidia-smi.bat").write_text(
            "@echo off\n"
            f'echo %* | findstr /C:"uuid,name" >nul && (echo GPU-1, Test card, {memory}, {driver}& exit /b 0)\n'
            f'echo %* | findstr /C:"driver_version" >nul && (echo {driver}& exit /b 0)\n'
            f'echo {memory}\n')
        return
    script = folder / "nvidia-smi"
    script.write_text(f'#!/bin/sh\ncase "$*" in *uuid,name*) echo "GPU-1, Test card, {memory}, {driver}";; '
                      f'*driver_version*) echo {driver};; *) echo {memory};; esac\n')
    script.chmod(0o755)


def install(env: dict) -> subprocess.CompletedProcess:
    if WINDOWS:
        command = ["powershell", "-NoProfile", "-ExecutionPolicy", "ByPass", "-Command",
                   f"irm {env['AUDIOQA_RELEASE_URL']}/install.ps1 | iex; exit $LASTEXITCODE"]
    else:
        command = ["sh", "-c", f"curl -LsSf {env['AUDIOQA_RELEASE_URL']}/install.sh | sh"]
    return subprocess.run(command, env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, encoding="utf-8", errors="replace")


def release_url(source: str) -> str:
    if source.startswith("https://"):
        return source
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=Path(source).resolve())
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return f"http://127.0.0.1:{server.server_port}"


def main() -> None:
    release = release_url(sys.argv[1])

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        temporary = Path(folder)
        bin_folder, home = temporary / "bin", temporary / "library"
        bin_folder.mkdir()
        inherited = {k: v for k, v in os.environ.items() if k.upper() != "PSMODULEPATH"}
        env = {**inherited, "PATH": f"{bin_folder}{os.pathsep}{os.environ['PATH']}", "AUDIOQA_HOME": str(home),
               "AUDIOQA_RELEASE_URL": release, "AUDIOQA_TORCH_BACKEND": "cpu", "AUDIOQA_MIN_DISK_GB": "5",
               "BROWSER": "true"}

        fake_card(bin_folder, 4096)
        refused = install(env)
        print(refused.stdout)
        assert refused.returncode != 0 and "has 4 GB" in refused.stdout
        assert not home.exists()

        fake_card(bin_folder, 8188, "579.99")
        refused = install(env)
        print(refused.stdout)
        assert refused.returncode != 0 and "This computer has version 579.99" in refused.stdout
        assert not home.exists()

        fake_card(bin_folder, 8188)
        for run in ("first installation", "update"):
            result = install(env)
            print(f"--- {run}\n{result.stdout}")
            assert result.returncode == 0, run
            address = json.loads((home / "state" / "server.json").read_text())["url"]
            with urllib.request.urlopen(f"{address}/api/state") as response:
                state = json.load(response)
            assert state["gpu"]["supported"], state
            assert state["autostart"] is (run == "first installation"), state
            off = urllib.request.Request(f"{address}/api/autostart", b'{"on": false}', {"Content-Type": "application/json"}, method="PUT")
            urllib.request.urlopen(off).close()
            with urllib.request.urlopen(address) as response:
                assert b"Audio Q&amp;A" in response.read()
            with urllib.request.urlopen(f"{address}/THIRD_PARTY_NOTICES.txt") as response:
                assert b"SIL OPEN FONT LICENSE" in response.read()

        uv = shutil.which("uv", path=f"{Path.home() / '.local/bin'}{os.pathsep}{env['PATH']}")
        tools = Path(subprocess.run([uv, "tool", "dir", "--bin"], env=env, text=True, capture_output=True, check=True).stdout.strip())
        program = shutil.which("audio-qa", path=str(tools))
        subprocess.run([program, "status"], env=env, check=True)
        subprocess.run([program, "uninstall", "--delete-library"], env=env, check=True)
        assert not home.exists(), list(home.rglob("*"))
        subprocess.run([uv, "tool", "uninstall", "audio-qa"], env=env, check=True)
    print("The installer works.")


if __name__ == "__main__":
    main()
