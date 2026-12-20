"""Pack the generation A/B inputs for a private Kaggle dataset and kernel."""
import hashlib
import json
import shutil
import tarfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SRC = Path.home() / "Documents/Hermes/audio-qa-app/eval/evidence_pilot/cloud_data/dev_inputs.jsonl"
WANT = "95f7c20bab982e0ef4d125f8130c2e392ff189ad270f29b197488c1ae5c6fc68"

data, kernel = HERE / "cloud_data", HERE / "kernel"
data.mkdir(exist_ok=True)
kernel.mkdir(exist_ok=True)
assert hashlib.sha256(SRC.read_bytes()).hexdigest() == WANT
shutil.copyfile(SRC, data / "dev_inputs.jsonl")
with tarfile.open(data / "audioqa.tar.gz", "w:gz") as t:
    t.add(ROOT / "audioqa", arcname="audioqa", filter=lambda i: None if "__pycache__" in i.name else i)
(data / "dataset-metadata.json").write_text(json.dumps({"title": "audioqa langchain ab inputs",
    "id": "adityaeh/audioqa-langchain-ab-inputs", "licenses": [{"name": "other"}]}, indent=1))
shutil.copyfile(HERE / "run.py", kernel / "run.py")
(kernel / "kernel-metadata.json").write_text(json.dumps({
    "id": "adityaeh/audioqa-langchain-ab", "title": "audioqa langchain ab", "code_file": "run.py", "language": "python",
    "kernel_type": "script", "is_private": True, "enable_gpu": True, "enable_internet": True,
    "dataset_sources": ["adityaeh/audioqa-langchain-ab-inputs"], "competition_sources": [], "kernel_sources": [],
    "model_sources": []}, indent=1))
for p in sorted(data.iterdir()):
    print(p.name, p.stat().st_size, hashlib.sha256(p.read_bytes()).hexdigest()[:16])
