"""Pack the Stage 5 generation inputs for Kaggle: questions + top-8 reranked hits + audioqa/answer.py.
Run (host): AQA_STAGE=final .venv/bin/python -I eval/kaggle_gen/pack.py  -> eval/kaggle_gen/data/
"""
import json
import os
import shutil
import sys
from pathlib import Path

os.environ["AQA_STAGE"] = "final"
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "eval")]
from answer_eval import OUT, subset_questions  # noqa: E402

D = ROOT / "eval" / "kaggle_gen" / "data"
D.mkdir(parents=True, exist_ok=True)
ret = json.loads((OUT / "retrieval.json").read_text())["rows"]
with (D / "inputs.jsonl").open("w") as f:
    for q in subset_questions():
        f.write(json.dumps({"id": q["id"], "question": q["question"], "hits": ret[q["id"]]["hits"][:8]}) + "\n")
shutil.copy(ROOT / "audioqa" / "answer.py", D / "answer.py")
(D / "dataset-metadata.json").write_text(json.dumps({"title": "audioqa stage5 gen inputs", "id": "adityaeh/audioqa-stage5-gen-inputs",
                                                     "licenses": [{"name": "CC0-1.0"}]}, indent=1))
print("rows", sum(1 for _ in (D / "inputs.jsonl").open()), "size MB", round((D / "inputs.jsonl").stat().st_size / 1e6, 1))
