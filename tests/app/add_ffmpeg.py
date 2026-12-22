import os
import shutil
from pathlib import Path

import imageio_ffmpeg

folder = Path(os.environ["RUNNER_TEMP"]) / "ffmpeg"
folder.mkdir()
shutil.copy(imageio_ffmpeg.get_ffmpeg_exe(), folder / ("ffmpeg.exe" if os.name == "nt" else "ffmpeg"))
with open(os.environ["GITHUB_PATH"], "a", encoding="utf-8") as f:
    f.write(f"{folder}\n")
