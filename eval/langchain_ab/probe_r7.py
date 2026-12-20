"""Quick check: does the LangChain cross-encoder (R7 setup) score pairs like the current reranker?"""
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT)]
from langchain_community.cross_encoders import HuggingFaceCrossEncoder  # noqa: E402

from audioqa.retrieval.rerank import INSTRUCT, PREFIX, SUFFIX, QwenReranker  # noqa: E402

template = (PREFIX + "<Instruct>: " + INSTRUCT
            + "\n<Query>: {{ messages | selectattr('role', 'eq', 'query') | map(attribute='content') | first }}"
            + "\n<Document>: {{ messages | selectattr('role', 'eq', 'document') | map(attribute='content') | first }}" + SUFFIX)
ce = HuggingFaceCrossEncoder(model_name="Qwen/Qwen3-Reranker-0.6B", model_kwargs={
    "device": "cuda", "max_length": 1536, "local_files_only": True, "model_kwargs": {"dtype": torch.float16},
    "prompts": {"none": ""}, "default_prompt_name": "none", "processor_kwargs": {"chat_template": template}})
rr = QwenReranker(device="cuda", max_length=1536)
q = "What colour did the team choose for the remote control case?"
docs = ["A: We decided on a yellow case, the company colour.", "B: The battery should last about a year.",
        "C: I think the remote should be blue, but we went with yellow in the end.", "D: Let's talk about the price, twelve euros.",
        "A: Speech recognition is too expensive for our budget.", "B: The case colour was not decided today."]
a = [float(x) for x in ce.score([(q, d) for d in docs])]
b = rr.score(q, docs)
print("langchain", [round(x, 3) for x in a])
print("current  ", [round(x, 3) for x in b])
print("same order", sorted(range(6), key=lambda i: -a[i]) == sorted(range(6), key=lambda i: -b[i]))
