# LangChain A/B test plan (written before any result)

Branch `exp/langchain-ab`, made from `v2` at commit 2815dc1. The `v2` checkout stays unchanged.

## Rule (Aditya, 2026-12-20)

Test LangChain in every place where it can replace project code. Use it only where it performs better than the current code or equal to it.

## Places and tests

| Row | Place | LangChain part | Type | Test |
|---|---|---|---|---|
| R1 | Answer prompt | `ChatPromptTemplate` | Wrapper | The rendered messages must be identical to the current prompt for all saved prompts (1,037 held-out and 119 development questions). CPU only. |
| R2 | JSON parsing | `PydanticOutputParser` | Wrapper | It must give the same result as `parse_json_output` on all saved raw model outputs. CPU only. |
| R3 | Model client | `ChatOllama`, same schema and parser | Wrapper | Generation test (G) and laptop latency (L). |
| R4 | Structured output | `ChatOllama.with_structured_output` (Pydantic, `json_schema`) | Wrapper, with a new schema text | Generation test (G) and laptop latency (L). |
| R5 | Retriever | `BaseRetriever` over our SQLite hybrid search | Wrapper | Retrieval test (S): same top-5 chunks in the same order. Latency difference. |
| R6 | Reranker step | Our Qwen reranker as a `BaseDocumentCompressor` in `ContextualCompressionRetriever` | Wrapper | Retrieval test (S), together with R5. |
| R7 | Reranker model call | `HuggingFaceCrossEncoder` + `CrossEncoderReranker` | Changes the scoring code | Retrieval test (S): quality and latency. |
| R8 | Embedder | `HuggingFaceEmbeddings` (sentence-transformers, last-token pooling from the model config) | Changes the encoding code | Vector agreement with the current embedder, then retrieval test (S) and CPU query latency. |
| R9 | Keyword search and fusion | `BM25Retriever` (rank_bm25) + `EnsembleRetriever` (weighted RRF, c = 60) | Changes the method | Retrieval test (S). |
| R10 | Vector store | `SQLiteVec` | — | Not run. The installed code (`langchain-community` 0.4.2) has no metadata filter, so it cannot limit the search to the selected recordings. The recording picker is a decided feature. |
| R11 | Chunking | `RecursiveCharacterTextSplitter`, sized to the current chunks | Changes the method | Re-index the 60-meeting library, then retrieval test (S). |
| R12 | Full question flow | LCEL chain: retriever, prompt, model, check | Composition | Unit test with fakes: same output as `Pipeline.ask`. Real behaviour follows from R1–R6 when they are identical. |
| — | Verifier, streaming, chat history, suggested questions | Chains, `.stream()`, message history | Not built | Deferred to the stage that builds them, with the same rule. |

## Data

- Development questions only: the 119 audited Stage 4 questions (91 answerable, 28 unanswerable). The held-out set is not used to choose anything.
- G and L use the saved top-5 passages (`dev_inputs.jsonl`, SHA-256 95f7c20b…).
- L and the latency parts of S use the same fixed 60-question laptop subset as the earlier pilots.
- S uses all 119 questions, searched in the gold recording(s) (the recording picker case). Quality metrics use the 91 answerable questions that have gold places.

## Runs

- **G (Kaggle, 2× T4, Ollama 0.40.23, qwen3.5:9b digest 56671c2ab938):** arms a0 = current client, a0r = current client again (noise floor), a1 = R3, a2 = R4. The arm order rotates per question.
- **L (laptop RTX 4070, fans at max, thermal guard):** arms a0, a1, a2 on the 60 subset, one question at a time.
- **S (laptop):** CPU question embedding and GPU reranker, as in the app. Arms: current, R5+R6, R7, R8, R9, R11.

## Decision rules

1. **Wrappers (R1, R2, R5, R6):** equal when the output is identical for every item. Latency is equal when the 95 % bootstrap interval of the paired median difference contains 0, or lies within ±5 % of the current median.
2. **Model client and structured output (R3, R4):** equal when all of these hold:
   - the answer/refuse decision agrees with a0 at least as often as a0r agrees with a0;
   - valid JSON and valid citations are not lower than a0;
   - the paired 95 % interval of the refusal-rate difference contains 0, on the answerable and on the unanswerable questions;
   - latency is equal by rule 1, for the median and the p95.

   If the answer texts differ beyond the a0r noise floor, the arm is not called equal without a judged comparison.
3. **Method changes (R7, R8, R9, R11):** substitute only when:
   - the paired difference to the current method is ≥ 0 for R@5 and for MRR (point estimate);
   - R@1 is not reliably worse (its 95 % interval does not lie entirely below 0);
   - search + rerank latency is equal or lower by rule 1.

   n = 91 is small, so a pass on these rows only qualifies the method for a confirmation run on the held-out set. That run is a separate step and needs Aditya's approval.
4. A row that fails stays on the current code. Results go to `RESULTS.md` with n and 95 % intervals. Cells with n < 30 are flagged.
