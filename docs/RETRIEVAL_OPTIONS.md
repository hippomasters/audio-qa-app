# Audio Q&A: retrieval stage options

This file lists options, facts and trade-offs. It does not choose. Aditya makes each decision.
Checks done on 15 Dec 2026. The text is STE-based: it applies ASD-STE100 rules, but nobody did a full compliance check.

## 1. Scope of this stage

The retrieval stage gets a question. It finds the transcript parts that can answer the question and sends them to the answer model.
Each answer must cite the speaker and the time. When the recording does not contain the answer, the app must refuse.
Input from the speech stack: segments with `speaker`, `start`, `end`, `text`.

| Term | Meaning |
|---|---|
| Chunk | One transcript part that the app stores and retrieves as one unit. |
| Turn | Consecutive speech of one speaker. |
| Dense search | Search by embedding vectors (similar meaning). |
| BM25 | Keyword search: a ranking function on matching words. No model, CPU only. |
| Hybrid | Dense search plus BM25. The app merges the two ranked lists. |
| RRF | Reciprocal Rank Fusion. It merges ranked lists by rank position, not by score. |
| Reranker | A second model. It scores each (question, chunk) pair again and changes the order. |
| LC | Long context: the full transcript goes into the prompt. |
| KV cache | GPU memory that the answer model uses for each prompt token. |
| num_ctx | The Ollama setting for the context length. |

| Label | Meaning |
|---|---|
| V | Verified: I read the primary page on 15 Dec 2026. |
| S | Secondary: search-result extract or third-party text. I did not read the full page. |
| M | Measured on the laptop. The file is given. |
| D | Derived: my calculation from V numbers. Not measured. |
| NM / NF | Not measured / not found. |

## 2. Facts that apply to all decisions

| Fact | Value | Label |
|---|---|---|
| GPU memory | 8,188 MiB (RTX 4070 Laptop) | M `bench/RESULTS.md` |
| Answer model `qwen3.5:9b` in Ollama | 6.6–7.6 GB; context 256K | V [1] |
| Qwen3.5-9B context | 262,144 tokens native; extensible up to 1,010,000 | V [2] |
| Qwen3.5-9B card advice | Keep at least 128K context "to preserve thinking capabilities" | V [2] |
| Ollama default context, GPU < 24 GiB | 4k tokens. The app must set `num_ctx` for more. | V [3] |
| Qwen3.5-9B layers | 32 layers. Only 8 use full attention (4 KV heads, head size 256). 24 use Gated DeltaNet. | V [2] |
| KV cache at f16 (Ollama default type) | About 32 KiB per token: 16K tokens = 0.5 GiB, 32K = 1 GiB, 128K = 4 GiB | D from [2][4]; Ollama real use NM |
| KV cache option | Ollama can quantize the KV cache (`OLLAMA_KV_CACHE_TYPE`) when Flash Attention is on | V [4] |
| Speech stack peak VRAM | Cohere Transcribe 4,802 MiB; Nemotron 1,054 MiB. They run before the Q&A. | M `bench/RESULTS.md` |
| Project rule | One model on the GPU at a time | `AGENTS.md` |
| Retrieval latency, all options below | Not measured | NM |

Transcript size of the 4 AMI meetings (reference transcripts in `eval/data/<id>/`):

| Meeting | Length in `reference.json` (s) | Lines (about one turn each) | `wc -w` words * |
|---|---|---|---|
| EN2002a | 2,142 | 746 | 10,500 |
| ES2004a | 1,049 | 260 | 3,654 |
| IS1009a | 806 | 195 | 2,766 |
| TS3003a | 1,476 | 242 | 3,486 |
| Total | | 1,443 | 20,406 |

\* M. The count includes the time and speaker labels (3–4 per line).
Cohere ASR output for IS1009a has 1,779 aligned words; Nemotron gives 379 speaker segments for it (M, `bench/logs/full/`).
Qwen3.5 token counts: NM. A BPE tokenizer gives at least one token per word, so EN2002a is above the 4k default (D).

## 3. Decision 1: chunk design

| Option | How | Effect on citations | Cost | Evidence |
|---|---|---|---|---|
| A. One segment per chunk | Each diarization segment is one chunk. | Exact speaker and time for each chunk. | Many short chunks ("Okay.") with little meaning. IS1009a: 379 segments (M). | NM |
| B. Speaker-turn window | Merge consecutive turns up to a size limit. Overlap 1–2 turns. Keep speaker, start, end per turn in metadata. | The answer can cite the exact turn inside the chunk. | Fewer chunks than A. | Prior file proposes 200–400 tokens; not tested |
| C. Fixed window | Window of N tokens or N seconds, with or without overlap. The current draft uses 500 words, no overlap, one "primary speaker" per chunk. | One speaker label is wrong for mixed chunks. The draft keeps the segment list as JSON to fix this. | Simplest code. | `index_transcript.py` (draft) |
| D. Context header (add-on to A–C) | Put recording name, speakers and time range in the text that the app embeds and indexes. | None | A fixed header needs no LLM call. Effect NM. | With LLM-written context: top-20 failures −35% (dense), −49% (+BM25), −67% (+reranker). Not meeting data. V [21] |

Notes:
- The user can rename speakers. If names are in the chunk text or header, a rename needs a new index. Speaker IDs in metadata and names at display time prevent this.
- Overlap puts the same turn in two chunks. Remove duplicates by turn ID before the prompt.

Measure: recall@k of gold turns for each option and size, number of chunks, index time, citation accuracy.

## 4. Decision 2: retrieval method

| Option | How | VRAM | Evidence |
|---|---|---|---|
| A. Dense only | LangChain `Chroma` vector store, similarity search | Embedder (section 5) | V [9] |
| B. BM25 only | LangChain `BM25Retriever` (uses `rank_bm25` `BM25Okapi`, in RAM) | 0 (CPU, no model) | V [11] |
| C. Hybrid A + B | LangChain `EnsembleRetriever`: one weight per retriever, weighted RRF | Embedder | V [10] |
| D. A, B or C + reranker | `Qwen3-Reranker-0.6B` scores the top N again | About 1.2 GB BF16 weights (D) on GPU, or 0 on CPU | Vendor runs on top-100: MTEB-R 65.80 with reranker, 61.82 with Qwen3-Embedding-0.6B alone. V [17] |

Facts and open points:
- Reranker time grows with N × chunk length. Laptop latency: NM.
- Meeting questions often contain names and product words. BM25 matches exact words. ASR errors in names can stop a BM25 match. Both points are not measured on our data.
- MeetingQA questions are sentences from the transcript itself [26]. BM25 can find the question line directly, so MeetingQA results can favour BM25.
- The prior file reports that hybrid search plus reranking lowered correct refusals (DeclineCraft). Not checked again. Measure refusals for each option.

Measure: recall@k and MRR on gold turns, correct refusals, p50/p95 latency of each step, peak VRAM.

## 5. Decision 3: embedding model

| Model | Licence | Size / dimensions / max input | Card scores | Ollama package | Label |
|---|---|---|---|---|---|
| Qwen3-Embedding-0.6B | Apache-2.0 | 0.6B / up to 1,024 (MRL) / 32K | MTEB (eng, v2): mean 70.70, retrieval 61.83 | `qwen3-embedding:0.6b` 639 MB (q8_0); fp16 1.2 GB [18] | V [15] |
| harrier-oss-v1-0.6b | MIT (the prior file said "not verified") | 0.6B / 1,024 / 32,768 | MTEB v2 (multilingual) 69.0. English-only score NF. | Not checked | V [14] |
| EmbeddingGemma 2 | Apache-2.0 | 740M total, 270M text only / 768 (MRL) / 8K | MTEB (multilingual, v2) 61.36 | Only EmbeddingGemma v1 found: 300M, 622 MB, 2K context [19]. v2: NF. | V [16] |
| all-MiniLM-L6-v2 | NF | NF | NF | — | Current draft baseline in `index_transcript.py` |

Notes:
- The card scores come from general benchmarks, not meeting speech. English and multilingual MTEB scores do not compare directly.
- Qwen3 models use a query instruction. Without it, retrieval can drop by about 1–5% [17]. Harrier also uses query prompts [14].
- The query and the chunks must use the same embedder. A change of embedder needs a new index.

VRAM conflict. The answer model uses 6.6 GB plus KV cache. The embedder and reranker need a place:

| Placement | GPU use | Effect |
|---|---|---|
| P1. Embedder and reranker on CPU | 0 | No conflict. CPU latency NM (i7-13700HX). |
| P2. Embedder on GPU at index time only; query embedding on CPU | Embedder only, while the LLM is not loaded | Agrees with the one-model rule. Index time adds to the wait before the first question (NM). Ollama `keep_alive` controls unload [4]. |
| P3. Embedder (and reranker) on GPU next to the LLM | 6.6 GB + KV + 0.6–1.2 GB per extra model + CUDA context | Breaks the `AGENTS.md` rule. Total is close to 8,188 MiB. NM. |
| P4. Ollama serves the embedder and the LLM | Ollama loads up to 3 models per GPU if they fit [4] | Same memory sum as P3. Ollama decides the placement. |

Measure: recall@k per model, index time per meeting, query embedding time (CPU and GPU), peak VRAM.

## 6. Decision 4: full transcript, retrieval, or a route by length

| Option | How | Advantages | Disadvantages | Evidence |
|---|---|---|---|---|
| A. LC | Full transcript with turn IDs, speakers and times in the prompt | No retrieval miss. The model sees all evidence before a refusal. | Prompt time grows with length (NM). Needs `num_ctx` above 4k [3]. KV memory (section 2). Models use the middle of long inputs less well [22]. | V [2][3][22] |
| B. Retrieval (RAG) | Top-k chunks in the prompt | Short prompt. Works for many recordings. | A retrieval miss gives a wrong answer or a wrong refusal. | NM |
| C. Route by length | LC when the transcript is below a token limit T, else RAG | Fixed rule. No extra LLM call. | T must come from measurement. | NM |
| D. Self-Route | RAG first. If the model says that it cannot answer, run LC. | Paper: with enough resources LC beats RAG on average; Self-Route cuts cost with similar results. | Each true refusal costs two LLM calls. Refusals are a scope requirement. | V [20] |

Notes:
- The 128K advice on the Qwen card [2] needs 4 GiB KV at f16 (D). That does not fit next to 6.6 GB of weights in 8 GB.
- Anthropic says that a knowledge base below 200,000 tokens can go fully into the prompt [21]. This is vendor advice for Claude, not for a local 9B model.

Measure on each of the 4 meetings: answer correctness, citation accuracy, correct refusals, time to first token and total answer time.
Also measure peak VRAM at `num_ctx` 8K, 16K and 32K.

## 7. Decision 5: vector store through LangChain

| Option | Hybrid search on a local install | LangChain package | Notes | Evidence |
|---|---|---|---|---|
| A. Chroma + BM25 in the app | Local Chroma has no sparse index: "not yet available in local setups" (maintainer). The hybrid Search API is Chroma Cloud only. Chroma's BM25 function itself runs locally. Hybrid = `BM25Retriever` + `EnsembleRetriever`. | `langchain-chroma` 1.2.0 (23 Nov 2026) [29]; `chromadb` latest 1.5.9 [30] | Keeps the resume item. The BM25 index lives in RAM; the app rebuilds it at start from the stored chunks. `$in` metadata filter selects recordings [8]. | V [5][6][7][10] |
| B. Qdrant, local mode (no server) | Yes: `RetrievalMode.HYBRID` with `FastEmbedSparse("Qdrant/bm25")` on a local path | `langchain-qdrant` | Replaces Chroma on the resume. | V [12] |
| C. LanceDB, embedded | Yes: vector search plus full-text index, RRF by default | LangChain page did not load; NF | Replaces Chroma on the resume. | V [13] |
| D. Chroma, dense only | No | `langchain-chroma` | Simplest. Use only if dense-only wins in section 4. | V [9] |

Facts for the "keep Chroma unless clearly worse" rule:
- Found: local Chroma has no native hybrid search. A LangChain work-around exists [10][11].
- Not found: evidence that Chroma is slower or less accurate for dense search at this size. The 4 meetings have 1,443 reference lines in total (M).
- The draft `requirements.txt` pins `chromadb` 1.1.0 and `langchain` 0.3.27. This file is not reviewed.

Measure: store query time against LLM time, app start time (BM25 rebuild), disk size.

## 8. Decision 6: questions over more than one recording

| Option | How | Effect | Cost |
|---|---|---|---|
| A. One collection, global top-k | `recording_id` in metadata; `$in` filter on the selected recordings [8] | One recording can fill all k places. | One search |
| B. Top-k for each recording, then merge | RRF or reranker on the merged list | Each selected recording gets candidates. | N searches; reranker cost × N |
| C. LC with all selected transcripts | All transcripts in one prompt | Only when the sum fits `num_ctx` and VRAM. The 4 meetings total 20,406 `wc` words (M). | Long prompt time (NM) |
| D. Route | LC for one short recording; B for more recordings | Combines C and B | As B or C |

Constraints:
- Speaker links across files are out of scope (`SCOPE.md`). "Speaker A" in two files can be two persons. Each citation needs the recording name, the speaker and the time.
- One BM25 index for all recordings gives other word weights than one index per recording.
- Public question sets have no cross-meeting questions for these meetings (NF). Own questions are necessary.

## 9. Measurement proposal on the 4 AMI meetings

This section does not fix evaluation details. Aditya decides them at the evaluation stage.

Public question sets (V on 15 Dec 2026, unless marked):

| Set | Licence | EN2002a | ES2004a | IS1009a | TS3003a | Gold data | Notes |
|---|---|---|---|---|---|---|---|
| QMSum [23] | MIT | none | 6 specific + 1 general (test) | 7 + 1 (train) | 6 + 1 (train) | Answers and relevant turn spans | Text transcripts without times |
| MISeD [24] | No licence file in the repository (NF) | none | 2 dialogs (test) | 2 (train) | 2 (train) | Responses and attribution spans | About 9.6 turns per dialog; 30.62% unanswerable overall (S [25]). Gemini Pro wrote the dialogs; humans checked them [24]. |
| MeetingQA [26] | CC BY-NC-SA 4.0 (non-commercial) | 98 questions, 37 no-answer (dev) | 25, 14 (test) | 18, 3 (test) | 18, 3 (train) | Extractive answer spans | Participants' own questions. "No answer" means that nobody answered in the meeting. |
| ELITR-Bench [27][31] | Data CC BY 4.0 (V) | none | none | none | none | 271 questions with answers | Uses ELITR meetings, not AMI (S [27]). Data zip has a password. |

The AMI corpus and its annotations use CC BY 4.0 [28].

Proposal:
1. Run every option on one frozen question set and on the same ASR transcripts.
2. First run retrieval-only metrics (no LLM, fast). Use them to remove weak options. Then run full answers on the remaining options.
3. Map public gold spans to ASR turns. QMSum and MISeD have no times, so align their text with the AMI word times (`eval/data/raw/ami_manual/words`). Report the share of spans that map.
4. Add own questions for EN2002a (not in QMSum or MISeD), for questions across recordings, and for unanswerable questions.
5. The project does no fine-tuning, so train and test splits both work as test data. The LLMs can have seen these public sets (risk NM).
6. Check that the MeetingQA non-commercial licence agrees with the project use.
7. Metrics come from `SCOPE.md`: retrieval, answer correctness, faithfulness, citation accuracy, correct refusals, latency per stage, plus peak VRAM.

## 10. Corrections to the prior research file

| Claim in `resources/research/rag-eval-stack.md` | Status on 15 Dec 2026 |
|---|---|
| Chroma has a local BM25, so hybrid search works in Chroma | Partly wrong. The BM25 function runs locally, but local Chroma has no sparse index. The hybrid Search API is Cloud only [5][6][7]. |
| harrier licence not verified | MIT [14] |
| ELITR-Bench is one of the AMI sets | It uses ELITR meetings, not AMI [27] |
| One AMI meeting fits the Qwen3.5-9B context on 8 GB | The model allows 262,144 tokens [2], but Ollama uses 4k by default on this GPU [3]. VRAM at larger `num_ctx`: NM. |
| Choose the 4 meetings from the MISeD/QMSum test split | Only ES2004a is in the test split. IS1009a and TS3003a are in train. EN2002a is in neither [23][24]. |

Local sources: `AGENTS.md`, `docs/SCOPE.md`, `bench/RESULTS.md`, `bench/logs/full/`, `eval/data/`, `index_transcript.py`, `requirements.txt`, `resources/research/rag-eval-stack.md`.

## Sources

[1] https://ollama.com/library/qwen3.5/tags — Ollama qwen3.5 tags (size, context)
[2] https://huggingface.co/Qwen/Qwen3.5-9B — Qwen3.5-9B model card
[3] https://docs.ollama.com/context-length — Ollama docs: context length
[4] https://docs.ollama.com/faq — Ollama FAQ (loaded models, KV cache type, keep_alive)
[5] https://docs.trychroma.com/integrations/embedding-models/chroma-bm25 — Chroma BM25 embedding function
[6] https://github.com/chroma-core/chroma/issues/6185 — Chroma issue 6185: BM25 for local setups
[7] https://docs.trychroma.com/cloud/search-api/overview — Chroma Search API overview (Cloud only)
[8] https://docs.trychroma.com/docs/querying-collections/metadata-filtering — Chroma metadata filtering
[9] https://docs.langchain.com/oss/python/integrations/vectorstores/chroma — LangChain Chroma integration
[10] https://reference.langchain.com/python/langchain-classic/retrievers/ensemble/EnsembleRetriever — LangChain EnsembleRetriever reference
[11] https://raw.githubusercontent.com/langchain-ai/langchain-community/main/libs/community/langchain_community/retrievers/bm25.py — LangChain BM25Retriever source
[12] https://docs.langchain.com/oss/python/integrations/vectorstores/qdrant — LangChain Qdrant integration
[13] https://docs.lancedb.com/search/hybrid-search — LanceDB hybrid search
[14] https://huggingface.co/microsoft/harrier-oss-v1-0.6b — harrier-oss-v1-0.6b model card
[15] https://huggingface.co/Qwen/Qwen3-Embedding-0.6B — Qwen3-Embedding-0.6B model card
[16] https://huggingface.co/google/embeddinggemma-2 — EmbeddingGemma 2 model card
[17] https://huggingface.co/Qwen/Qwen3-Reranker-0.6B — Qwen3-Reranker-0.6B model card
[18] https://ollama.com/library/qwen3-embedding/tags — Ollama qwen3-embedding tags
[19] https://ollama.com/library/embeddinggemma/tags — Ollama embeddinggemma tags
[20] https://arxiv.org/abs/2407.16833 — Self-Route: RAG or Long-Context LLMs
[21] https://www.anthropic.com/research/contextual-retrieval — Anthropic: Contextual Retrieval
[22] https://arxiv.org/abs/2307.03172 — Lost in the Middle
[23] https://github.com/Yale-LILY/QMSum — QMSum repository
[24] https://github.com/google-research-datasets/MISeD — MISeD repository
[25] https://arxiv.org/html/2405.01121v3 — MISeD paper
[26] https://github.com/adobe-research/meetingqa — MeetingQA repository
[27] https://github.com/utter-project/ELITR-Bench — ELITR-Bench repository
[28] https://groups.inf.ed.ac.uk/ami/corpus/license.shtml — AMI corpus licence
[29] https://pypi.org/project/langchain-chroma — langchain-chroma on PyPI
[30] https://pypi.org/project/chromadb — chromadb on PyPI
[31] https://aclanthology.org/2025.coling-main.28.pdf — ELITR-Bench paper (COLING 2025)
