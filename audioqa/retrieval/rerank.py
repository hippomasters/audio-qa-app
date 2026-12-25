"""Optional reranker: Qwen3-Reranker-0.6B scores (question, chunk) pairs with a yes/no judgement."""

from __future__ import annotations

from .store import Hit

PREFIX = ("<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and the Instruct provided. "
          "Note that the answer can only be \"yes\" or \"no\".<|im_end|>\n<|im_start|>user\n")
SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
INSTRUCT = "Given a question about a meeting recording, judge whether the transcript passage answers the question"


class QwenReranker:
    def __init__(self, hf_id: str = "Qwen/Qwen3-Reranker-0.6B", device: str = "cpu", max_length: int = 768, offline: bool = True):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.device, self.max_length = device, max_length
        self.tok = AutoTokenizer.from_pretrained(hf_id, padding_side="left", local_files_only=offline)
        dtype = torch.float16 if device.startswith("cuda") else torch.float32
        self.model = AutoModelForCausalLM.from_pretrained(hf_id, dtype=dtype, local_files_only=offline).to(device).eval()
        self.yes = self.tok.convert_tokens_to_ids("yes")
        self.no = self.tok.convert_tokens_to_ids("no")

    def _encode(self, texts: list[str]):
        """Token batch of at most `max_length`. A long prompt loses the end of the passage, never SUFFIX: its last position is scored."""
        end = len(self.tok(SUFFIX)["input_ids"])
        ids = [i if len(i) <= self.max_length else i[: self.max_length - end] + i[-end:] for i in self.tok(texts)["input_ids"]]
        return self.tok.pad({"input_ids": ids}, return_tensors="pt")

    def score(self, question: str, docs: list[str], batch_size: int = 4) -> list[float]:
        import torch

        out: list[float] = []
        with torch.inference_mode():
            for a in range(0, len(docs), batch_size):
                texts = [f"{PREFIX}<Instruct>: {INSTRUCT}\n<Query>: {question}\n<Document>: {d}{SUFFIX}" for d in docs[a : a + batch_size]]
                enc = self._encode(texts).to(self.device)
                logits = self.model(**enc).logits[:, -1, :]
                two = torch.stack([logits[:, self.no], logits[:, self.yes]], dim=1).float()
                out += torch.softmax(two, dim=1)[:, 1].cpu().tolist()
        return out

    def rerank(self, question: str, hits: list[Hit], k: int | None = None) -> list[Hit]:
        scores = self.score(question, [h.text for h in hits])
        order = sorted(range(len(hits)), key=lambda i: -scores[i])
        res = []
        for i in order[: k or len(hits)]:
            h = hits[i]
            res.append(Hit(h.chunk_rowid, h.chunk_id, h.recording_id, h.start, h.end, h.text, scores[i], h.turns,
                           {**(h.scores or {}), "rerank": scores[i]}))
        return res


def rerank_with(scorer, question: str, hits: list[Hit], k: int | None = None) -> list[Hit]:
    """Same as QwenReranker.rerank for any object with score(question, docs) (used in tests)."""
    scores = scorer.score(question, [h.text for h in hits])
    order = sorted(range(len(hits)), key=lambda i: -scores[i])
    return [Hit(hits[i].chunk_rowid, hits[i].chunk_id, hits[i].recording_id, hits[i].start, hits[i].end, hits[i].text, scores[i],
                hits[i].turns, {**(hits[i].scores or {}), "rerank": scores[i]}) for i in order[: k or len(hits)]]
