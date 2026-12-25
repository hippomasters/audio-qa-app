from __future__ import annotations

import argparse
import os
import shutil
import sys
import webbrowser
from pathlib import Path

from . import __version__, autostart, error_page, gpu_check, service, shortcut
from .paths import Paths

SYSTEM_OLLAMA_MODELS = (Path("/usr/share/ollama/.ollama/models"), Path("/var/lib/ollama"))


def _open(paths: Paths, _: argparse.Namespace) -> int:
    url = service.start_in_background(paths)
    if not webbrowser.open(url):
        print(f"Open this address in your browser: {url}")
    return 0


def _start(paths: Paths, _: argparse.Namespace) -> int:
    service.start_in_background(paths)
    return 0


def _autostart(paths: Paths, args: argparse.Namespace) -> int:
    autostart.switch(paths, args.state == "on")
    print(f"Start with the computer: {'on' if autostart.enabled() else 'off'}")
    return 0


def _serve(paths: Paths, _: argparse.Namespace) -> int:
    service.ignore_hangup()
    service.serve(paths)
    return 0


def _stop(paths: Paths, _: argparse.Namespace) -> int:
    print("Audio Q&A stopped." if service.stop(paths) else "Audio Q&A does not run.")
    return 0


def _status(paths: Paths, _: argparse.Namespace) -> int:
    gpu = gpu_check.check()
    url = service.running_url(paths)
    print(f"Version:        {__version__}")
    print(f"Running:        {url or 'no'}")
    print(f"Graphics card:  {f'{gpu.name}, {gpu.memory_mib / 1024:.1f} GB' if gpu.supported else gpu.message}")
    print(f"Files:          {paths.root}")
    return 0 if gpu.supported else 1


def _shortcut(paths: Paths, _: argparse.Namespace) -> int:
    print(f"Added {shortcut.install(paths)}")
    return 0


def _size(folder: Path) -> str:
    def stop(error: OSError) -> None:
        raise error

    try:
        total = sum(os.lstat(os.path.join(parent, name)).st_size
                    for parent, _, names in os.walk(folder, onerror=stop) for name in names)
    except OSError:
        return "size unknown"
    return f"{total / 1e9:.1f} GB"


def _present(path: Path) -> bool:
    try:
        path.stat()
    except FileNotFoundError:
        return False
    except OSError:
        pass
    return True


def _list_models() -> None:
    from huggingface_hub.constants import HF_HUB_CACHE

    from . import downloads

    folders = [Path(HF_HUB_CACHE).absolute() / f"models--{repo.replace('/', '--')}" for repo in downloads.repositories().values()]
    folders = [folder for folder in folders if _present(folder)]
    if folders:
        print("These downloaded models stay on this computer. Other programs can use them. To remove one, delete its folder:")
        for folder in folders:
            print(f"  {folder} ({_size(folder)})")


def _mention_ollama_model() -> None:
    from . import ollama

    name, tag = ollama.ANSWER_MODEL.split(":")
    own = os.environ.get("OLLAMA_MODELS")
    stores = [*([Path(own)] if own else []), Path.home() / ".ollama" / "models", *SYSTEM_OLLAMA_MODELS]
    found = False
    for store in stores:
        try:
            found = found or (store / "manifests" / "registry.ollama.ai" / "library" / name / tag).is_file()
        except OSError:
            continue
    if found or shutil.which("ollama"):
        start = "Your Ollama has" if found else "Your own Ollama can have"
        print(f"{start} the answer model {ollama.ANSWER_MODEL}. To remove it, run: ollama rm {ollama.ANSWER_MODEL}")


def _uninstall(paths: Paths, args: argparse.Namespace) -> int:
    service.stop(paths)
    shortcut.remove()
    autostart.disable()
    if args.delete_library:
        try:
            if paths.root.exists():
                shutil.rmtree(paths.root)
        except OSError as exc:
            raise service.StartError(f"Some files could not be deleted: {exc}. Delete this folder yourself: {paths.root}") from exc
        print("Deleted all recordings, transcripts and answers.")
    elif _present(paths.root):
        print(f"Your recordings and transcripts are still in {paths.root}")
        if _present(paths.ollama):
            print(f"The answer engine and answer model of Audio Q&A are in {paths.ollama} ({_size(paths.ollama)})")
    print("To remove the program, run: uv tool uninstall audio-qa")
    _list_models()
    _mention_ollama_model()
    return 0


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="audio-qa", description="Ask questions about your recordings. Everything stays on this computer.")
    parser.add_argument("--version", action="version", version=__version__)
    commands = parser.add_subparsers(dest="command", metavar="command")
    parser.set_defaults(run=_open)
    commands.add_parser("open", help="start the application and open it in the browser (default)").set_defaults(run=_open)
    commands.add_parser("start", help="start the application without the browser").set_defaults(run=_start)
    login = commands.add_parser("autostart", help="start with the computer: on or off")
    login.add_argument("state", choices=("on", "off"))
    login.set_defaults(run=_autostart)
    commands.add_parser("serve", help="run the application in this terminal").set_defaults(run=_serve)
    commands.add_parser("stop", help="stop the application").set_defaults(run=_stop)
    commands.add_parser("status", help="show the version, the graphics card and the location of the files").set_defaults(run=_status)
    commands.add_parser("shortcut", help="add Audio Q&A to the applications menu").set_defaults(run=_shortcut)
    remove = commands.add_parser("uninstall", help="stop the application and remove the menu entry")
    remove.add_argument("--delete-library", action="store_true", help="also delete all recordings, transcripts and answers")
    remove.set_defaults(run=_uninstall)
    args = parser.parse_args(argv)
    try:
        sys.exit(args.run(Paths.default(), args))
    except service.StartError as exc:
        print(exc, file=sys.stderr)
        if args.run is _open and not (sys.stderr and sys.stderr.isatty()):
            error_page.show(str(exc))
        sys.exit(service.EXPLAINED if args.run is _serve else 1)


if __name__ == "__main__":
    main()
