"""Real end-to-end check of the LangChain Pipeline on the laptop (5 development questions).

Compares, per question: the chunks in the prompt with the saved Stage 4 top-5 chunks, and the answer text with
the laptop A/B run (arm a0, same Ollama and model) for the same question. Records time per stage.
Run: bench/run-env.sh .venv/bin/python -I eval/langchain_ab/smoke_pipeline.py
"""
import hashlib
import json
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MAIN = Path.home() / "Documents/Hermes/audio-qa-app"
sys.path[:0] = [str(ROOT), str(ROOT / "eval")]

import torch  # noqa: E402

from audioqa import lc  # noqa: E402
from audioqa.pipeline import Pipeline  # noqa: E402
from audioqa.retrieval import Store  # noqa: E402
from audioqa.retrieval.embed import SPECS, HFEmbedder  # noqa: E402
from audioqa.retrieval.rerank import QwenReranker  # noqa: E402

torch.set_num_threads(12)
rows = sorted((json.loads(l) for l in (MAIN / "eval/evidence_pilot/cloud_data/dev_inputs.jsonl").read_text().splitlines()),
              key=lambda r: hashlib.sha256(("evidence-pilot-v1:" + r["id"]).encode()).digest())[:5]
lap = {}
for line in (ROOT / "eval/langchain_ab/laptop/gen/predictions-11434.jsonl").read_text().splitlines():
    r = json.loads(line)
    if r["arm"] == "a0":
        lap[r["id"]] = r["text"]
store = Store(str(MAIN / "eval/results/library/db/harrier-0.6b/turn500_o2+hdr.sqlite"), SPECS["harrier-0.6b"].dim)
p = Pipeline(store, HFEmbedder(SPECS["harrier-0.6b"], "cpu", 512), lc.make_chat("qwen3.5:9b", "http://localhost:11434"),
             QwenReranker(device="cuda", max_length=1536), top_k=5, pool=20)
out = []
for r in rows:
    a = p.ask(r["question"], r["scope"])
    with urllib.request.urlopen("http://localhost:11434/api/ps", timeout=10) as f:
        m = [x for x in json.load(f)["models"] if x["name"] == "qwen3.5:9b"][0]
    out.append({"id": r["id"], "same_chunks_as_saved": [h.chunk_id for h in a.hits] == [h["chunk_id"] for h in r["hits"]],
                "same_text_as_ab_a0": json.dumps(a.raw, ensure_ascii=False) == json.dumps(json.loads(lap[r["id"]]), ensure_ascii=False)
                if a.raw is not None else None,
                "answerable": a.answerable, "gpu_share": round(m["size_vram"] / m["size"], 3),
                "timings": {k: round(v, 3) for k, v in a.timings.items()}})
    print(json.dumps(out[-1]), flush=True)
(ROOT / "eval/langchain_ab/out").mkdir(exist_ok=True)
(ROOT / "eval/langchain_ab/out/smoke_pipeline.json").write_text(json.dumps(out, indent=1))
urllib.request.urlopen(urllib.request.Request("http://localhost:11434/api/generate", data=b'{"model":"qwen3.5:9b","keep_alive":0}'), timeout=60).read()
print("SMOKE_DONE")
