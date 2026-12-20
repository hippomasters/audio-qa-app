"""Control for smoke_pipeline.py: same memory state (reranker on the GPU), old HTTP client, same question."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
MAIN = Path.home() / "Documents/Hermes/audio-qa-app"
sys.path[:0] = [str(ROOT), str(ROOT / "eval")]

from audioqa import lc  # noqa: E402
from audioqa.answer import OllamaLLM, generate_answer  # noqa: E402
from audioqa.retrieval.rerank import QwenReranker  # noqa: E402

QID = "qmsum-IS1009d-00"
row = next(json.loads(l) for l in (MAIN / "eval/evidence_pilot/cloud_data/dev_inputs.jsonl").read_text().splitlines()
           if json.loads(l)["id"] == QID)
a0 = next(json.loads(l)["text"] for l in (ROOT / "eval/langchain_ab/laptop/gen/predictions-11434.jsonl").read_text().splitlines()
          if json.loads(l)["id"] == QID and json.loads(l)["arm"] == "a0")
rr = QwenReranker(device="cuda", max_length=1536)
rr.score("warm up", ["warm up document"] * 4)
hits = [SimpleNamespace(**h) for h in row["hits"]]
raw_old, _ = generate_answer(OllamaLLM(model="qwen3.5:9b"), row["question"], hits)
raw_lc, _ = lc.generate_structured(lc.make_chat("qwen3.5:9b", "http://localhost:11434"), row["question"], hits)
print(json.dumps({"old_client_equals_a0": raw_old == json.loads(a0), "langchain_equals_old_client_same_memory_state": raw_old == raw_lc}))
OllamaLLM(model="qwen3.5:9b").unload()
