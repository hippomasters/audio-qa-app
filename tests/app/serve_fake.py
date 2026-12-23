import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1]), str(HERE.parent), str(HERE)]


def main() -> None:
    import uvicorn

    from audioqa.app import autostart, downloads
    from audioqa.app.database import Database
    from audioqa.app.engine import Engine
    from audioqa.app.events import EventBus
    from audioqa.app.paths import Paths
    from audioqa.app.server import create_app

    import fake_models

    port = int(sys.argv[1])
    with tempfile.TemporaryDirectory(prefix="audio-qa-") as folder:
        paths = Paths(Path(folder))
        paths.create()

        def missing():
            if "setup" not in sys.argv:
                return []
            return [i for i in downloads.items() if i.id in ("speech", "answers") and not (paths.state / f"{i.id}.fake").exists()]

        downloads.check_space = lambda *_: None
        login = {"on": True}
        autostart.enabled = lambda: login["on"]
        autostart.switch = lambda _, on: login.update(on=on)
        engine = Engine(paths, Database(paths.database), EventBus(), fake_models.models_main, fake_models.download_main,
                        fake_models.FakeRuntime(), fake_models.GPU, missing, suggest="suggest" in sys.argv)

        def quit_() -> None:
            server.should_exit = True

        server = uvicorn.Server(uvicorn.Config(create_app(engine, port, "test", quit_), port=port, log_level="warning",
                                               timeout_graceful_shutdown=2))
        server.run()


if __name__ == "__main__":
    main()
