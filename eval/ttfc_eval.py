"""Stage 5: time to first chat (TTFC) for new 10-30 min recordings, end to end, on the laptop.

One process acts as the background service. For each new file:
  speech models load (if not loaded) -> ingest + ASR + diarize + align  (= transcript ready)
  -> speech models unload -> embedder load on GPU -> chunk + embed + SQLite insert (= search ready)
  -> embedder unload -> reranker load -> embed query + search + rerank -> unload reranker -> load Ollama + generate
TTFC = time from "file added" to the first answer token, and to the full answer. Every stage is timed.
GPU rule: one model family on the GPU at a time; release the reranker before loading Ollama.
Run (host): AQA_STAGE=final bench/run-env.sh .venv/bin/python -I eval/ttfc_eval.py  -> eval/results/final/ttfc.json
"""
from __future__ import annotations

import json
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))

import thermal  # noqa: E402
from library_retrieval import CHUNKERS  # noqa: E402
from retrieval_eval import VramSampler  # noqa: E402

OUT = ROOT / "eval" / "results" / "final"
AUDIO = ROOT / "eval" / "data" / "audio"
# Run 0 = cold process (reported apart). Then 4 different meetings per length bin (about 11-16, 17-20, 28-31 min),
# interleaved, so per-bin medians and a TTFC-vs-audio-length fit (slope with bootstrap CI) can be reported (n = 12).
FILES = ["ES2010a",
         "IS1009a", "ES2004a", "ES2007b",
         "IS1006a", "ES2003a", "IS1008b",
         "IS1008a", "ES2012a", "IS1009c",
         "ES2010a", "ES2007a", "ES2010c"]
QUESTION = "What did the team decide in this meeting?"
EMB, CHUNKER = "harrier-0.6b", "turn500_o2"


def ollama_ps() -> list[dict]:
    with urllib.request.urlopen("http://localhost:11434/api/ps", timeout=10) as r:
        return json.loads(r.read()).get("models", [])


def main() -> None:
    import torch
    from audioqa.answer import OllamaLLM, generate_answer
    from audioqa.retrieval import Store, rrf
    from audioqa.retrieval.chunking import with_header
    from audioqa.retrieval.embed import SPECS, HFEmbedder
    from audioqa.retrieval.rerank import QwenReranker
    from audioqa.transcriber import Transcriber

    torch.set_num_threads(12)
    if VramSampler.read() > 600:
        sys.exit("GPU is in use")
    spec = SPECS[EMB]
    q_emb = HFEmbedder(spec, "cpu", 512)  # question embedder stays on the CPU (decision R2)
    q_emb.encode_queries(["warm up"], 1)
    llm = OllamaLLM(model="qwen3.5:9b", num_ctx=8192, max_tokens=512)
    tr = Transcriber(measure_vram=False)
    runs = []
    tmp = Path(tempfile.mkdtemp(prefix="aqa_ttfc_"))
    for n, m in enumerate(FILES):
        thermal.guard()
        r: dict = {"file": m, "pass": n}
        with VramSampler() as vs:
            t_add = time.perf_counter()
            t = time.perf_counter()
            tr.asr.load()
            r["asr_load_s"] = time.perf_counter() - t
            def switch(stage, fraction):
                if stage == "diarize" and fraction == 0.0 and "asr_unload_s" not in r:
                    start = time.perf_counter()
                    tr.asr.unload()
                    r["asr_unload_s"] = time.perf_counter() - start
                    start = time.perf_counter()
                    tr.diarizer.load()
                    r["diarizer_load_s"] = time.perf_counter() - start
            transcript = tr.transcribe(AUDIO / f"{m}.wav", progress=switch, display_name=f"{m}.wav")
            r["speech_stages_s"] = {k: round(v, 3) for k, v in transcript.timings.items()}
            r["audio_s"] = transcript.duration_s
            r["t_transcript_ready_s"] = time.perf_counter() - t_add
            t = time.perf_counter()
            tr.unload()
            r["speech_unload_s"] = time.perf_counter() - t

            t = time.perf_counter()
            emb = HFEmbedder(spec, "cuda", 1024)
            r["embedder_load_s"] = time.perf_counter() - t
            t = time.perf_counter()
            chunks = CHUNKERS[CHUNKER](transcript.segments, transcript.recording_id)
            texts = [with_header(c, f"{m}.wav") for c in chunks]
            r["chunk_s"] = time.perf_counter() - t
            t = time.perf_counter()
            vecs = emb.encode_documents(texts, 16)
            torch.cuda.synchronize()
            r["embed_s"] = time.perf_counter() - t
            t = time.perf_counter()
            db = tmp / f"{m}_{n}.sqlite"
            st = Store(str(db), spec.dim)
            st.add_recording(transcript.recording_id, f"{m}.wav", transcript.duration_s)
            st.add_chunks(chunks, vecs, texts)
            r["insert_s"] = time.perf_counter() - t
            r["n_chunks"] = len(chunks)
            t = time.perf_counter()
            emb.unload()
            del emb
            r["embedder_unload_s"] = time.perf_counter() - t
            r["t_search_ready_s"] = time.perf_counter() - t_add

            t = time.perf_counter()
            rr = QwenReranker(device="cuda", max_length=1536)
            r["reranker_load_s"] = time.perf_counter() - t
            t_q = time.perf_counter()
            t = time.perf_counter()
            qv = q_emb.encode_queries([QUESTION])[0]
            r["q_embed_s"] = time.perf_counter() - t
            t = time.perf_counter()
            hits = rrf([st.dense_search(qv, 50, [transcript.recording_id]), st.bm25_search(QUESTION, 50, [transcript.recording_id])],
                       20, names=["dense", "bm25"])
            r["q_search_s"] = time.perf_counter() - t
            t = time.perf_counter()
            sc = rr.score(QUESTION, [h.text for h in hits])
            order = sorted(range(len(hits)), key=lambda j: -sc[j])[:5]
            top = [hits[j] for j in order]
            r["q_rerank_s"] = time.perf_counter() - t
            t = time.perf_counter()
            del rr
            import gc
            gc.collect()
            torch.cuda.empty_cache()
            r["reranker_unload_s"] = time.perf_counter() - t
            t = time.perf_counter()
            llm.generate("Reply with OK.", "OK?", None)  # loads the LLM into Ollama
            r["llm_load_s"] = time.perf_counter() - t
            ps = [x for x in ollama_ps() if x.get("name", "").startswith("qwen3.5:9b")]
            if ps:
                r["llm_gpu_share"] = round(ps[0].get("size_vram", 0) / max(1, ps[0].get("size", 1)), 3)
            before_generation = time.perf_counter()
            raw, res = generate_answer(llm, QUESTION, top)
            r["q_ttft_s"], r["q_generate_s"] = res.ttft_s, res.total_s
            r["q_total_s"] = time.perf_counter() - t_q
            r["t_first_token_s"] = None if res.ttft_s is None else before_generation - t_add + res.ttft_s
            r["t_first_answer_s"] = time.perf_counter() - t_add
            r["answer_valid_json"] = raw is not None
            t = time.perf_counter()
            llm.unload()
            r["qa_unload_s"] = time.perf_counter() - t
            st.close()
        r["vram_peak_mib"], r["vram_base_mib"] = vs.peak, vs.base
        r = {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}
        runs.append(r)
        print(json.dumps(r), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "ttfc.json").write_text(json.dumps({"question": QUESTION, "runs": runs}, indent=1))
    print("done")


if __name__ == "__main__":
    main()