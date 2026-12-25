# Map of tests and evaluation scripts

Made by `scripts/code_map.py`. Do not edit. The text comes from names and docstrings, so check the code before you rely on it. The application and the pipeline are in [MAP.md](../MAP.md).

## audioqa

### `audioqa/app/web/e2e/app.spec.ts`

L37 add a recording, ask, check the source and play it; L58 a phrase of the answer leads to the words behind it; L76 say clearly that no answer was found; L85 open at the newest answer; L95 what came before and after a quote; L104 name a voice at the table; L117 find every time a word was said; L131 keep notes, cut a clip and save both; L169 read, search and play the full transcript; L186 show a quote in the transcript; L192 correct a line that was misheard; L206 rename a recording, and use the keyboard; L233 choose the colours and keep them; L244 start with the computer can be switched off; L258 the installed page explains when the application does not run; L271 an incomplete file keeps its warning; L286 sources that cannot load say so; L296 a failed retry keeps the question; L310 ask about several recordings; L322 cancel a recording and a question; L337 explain a file that cannot be used; L343 fit on a small screen; L352 show a recording again when it cannot be deleted; L367 say when the library cannot be used, and continue by itself; L389 delete a recording and quit; L404 download the models at first start

### `audioqa/app/web/src/format.test.ts`

L7 shows times; L11 shows sizes; L15 names speakers; L25 joins lines of one speaker and breaks long monologues; L35 finds the line at a time; L41 reduces loudness values and keeps the loudest; L46 describes the scope

### `audioqa/app/web/src/proof.test.ts`

L9 compares words without endings and signs; L13 keeps the answer text complete; L19 marks words of the quotes, and words that only the app uses; L25 points to the quote with the most matching words; L33 splits a phrase when the words come from different places; L38 gives times to words when the transcript has none; L46 works without quotes

### `audioqa/app/web/src/spoken.test.ts`

L23 finds the line and word at a time, and the newer line when two overlap; L27 keeps the earlier long line while a short one inside it has ended; L31 finds the lines of a citation; L38 joins quotes that share lines and keeps the others apart; L45 measures how much each person speaks; L51 collects the sound of one person; L57 counts a word in every form

## bench

### `bench/fetch_models.py`

### `bench/speech_bench.py`

Isolated CUDA latency measurements; see bench/README.md.

L19 `Memory`; L22 `Monitor`; L49 `load`; L92 `main`

### `bench/verify_ami.py`

## eval

### `eval/answer_eval.py`

Stage 4: answer-generation measurements on a fixed dev subset of test_v1.jsonl.

L49 `load_q`; L53 `phase_subset`; L83 `final_questions`; L92 `subset_questions`; L109 `phase_retrieve`; L172 `Hit`; L178 `phase_generate`; L220 `main`

### `eval/answer_judge.py`

LLM judge for Stage 4. GPT-6.3 Astra through the Codex subscription (`hermes chat --provider openai-codex`), batches of ~25.

L43 `configs`; L52 `pack`; L99 `make_prompt`; L109 `run`; L179 `main`

### `eval/answer_judge_dedup.py`

Stage 4 judge, deduplicated: ONE prompt holds every question once (gold + shared passages once) and the answers of all configurations. pack -> eval/results/answer/judge/dedup_batches.jsonl run -> judge/out.jsonl (same record format as answer_judge.py, key = model|kK|id)

L20 `build_items`; L51 `render`; L58 `pack`; L64 `prompt_of`; L72 `run`

### `eval/answer_report.py`

Print the tables of ANSWER.md (markdown) from eval/results/answer/scores.json, retrieval.json and judge/out.jsonl.

L16 `f`; L20 `row`

### `eval/answer_score.py`

Stage 4 scoring: non-LLM metrics + judge scores -> eval/results/answer/scores.json (all numbers of ANSWER.md).

L26 `pct`; L31 `mean`; L36 `load_judge`; L48 `per_question`; L73 `refusal_stats`; L84 `choose_floor` (Choose the floor on half A: maximise refusal decision accuracy (ties: the lowest floor)); L100 `judge_stats` (Judge means over all answerable questions (refused = 0 for correctness) and over answered ones); L130 `main`

### `eval/answer_v2/build.py`

Build complete prompts for the Kaggle runner. One line per (question, context); arms are (model, context, prompt).

L26 `lines`; L30 `questions`; L34 `question_set`; L42 `hit`; L46 `transcript`; L52 `top_blocks`; L56 `fit_blocks` (The full recordings when they fit, else the best passages of the pool up to the budget); L65 `contexts`; L70 `main`

### `eval/answer_v2/launch.py`

Host: upload one run, start its Kaggle kernels, wait, download. Usage: launch.py <run name> [kernel parts, default AB]

L16 `call`; L28 `safe` (Kaggle errors can repeat credentials: never log long opaque strings); L33 `slug`

### `eval/answer_v2/long_turns.py`

Check the cut of long turns: prompt size and evidence for talks with one speaker, and keyword search on the 60 meetings.

L29 `solo` (Real transcript segments of several meetings, all given to one speaker, 170 words a minute); L43 `prompt_tokens`; L66 `places_of`

### `eval/answer_v2/prompts.py`

Prompt candidates for the answer step.

L26 `schema`; L33 `user`

### `eval/answer_v2/score.py`

Free measures, blinded judge packs and paired scores.

L29 `lines`; L33 `questions`; L37 `parse`; L45 `check` (Same rules as audioqa/verify.py: a valid answer needs the flag, one existing citation and text); L60 `baseline_rows` (The current pipeline and its earlier best variant, on the same questions (Kaggle runs of 18 Dec, same Ollama version)); L73 `load`; L92 `stems`; L96 `group`; L101 `paired`; L110 `show`; L114 `free`; L131 `signature`; L135 `judge`; L198 `final`

### `eval/answer_v2/speaker_official.py`

Official speech metrics (eval/speech_eval.py) on the 60 library transcripts, before and after audioqa.align.repair_sentences.

L17 `score`

### `eval/answer_v2/speaker_repair.py`

Test sentence-based speaker repair on the 60 library transcripts: words with the right speaker, before and after.

L18 `norm`; L22 `sentences`; L34 `majority`; L47 `edges` (Only the first or last n words of a sentence move, and only to the speaker who has the rest of it); L65 `score`

### `eval/answer_v2/tokens.py`

Check the token estimate of audioqa/context.py against a real tokenizer on all library transcripts.

### `eval/answer_v2/worker.py`

Kaggle runner: sends ready prompts to Ollama. Two graphics cards, one Ollama server and one list of arms for each.

L18 `api`; L24 `ask`; L35 `valid`; L43 `lane`; L76 `main`

### `eval/audit_batch_reviewer.py`

Reviewer 1 (Codex gpt-6.3-astra), BATCHED: few large calls, each meeting transcript once per call. Usage: python3 eval/audit_batch_reviewer.py <out.jsonl> <max_chars_per_call> <hermes chat model args...> Skips ids already parsed in out. One call at a time. On a 429 / usage-limit message: stop (no retry). Only items whose JSON did not parse get ONE more call. Call log: eval/questions/audit/gpt_batch_calls.jsonl.

L36 `item_block`; L57 `tr_block`; L62 `make_batches`; L82 `parse_arr`; L93 `call`; L114 `save`

### `eval/audit_gemma_packets.py`

Build compact map-reduce packets for reviewer 2 (Gemma 4 31B, 4-bit, T4 x2, ~5-6k token budget).

L35 `windows_for`; L59 `reduce_head`; L75 `chunk_passages`; L91 `build`

### `eval/audit_ingest.py`

Turn the raw Gemma kernel output into reviewer_gemma.jsonl (parsed verdicts). Usage: python3 eval/audit_ingest.py <kernel reviewer_gemma.jsonl> [more files...] (merges; later files fill ids that failed before)

L11 `parse`

### `eval/audit_questions.py`

Independent audit of the 210 AI-drafted questions (own items of test_v1.jsonl).

L51 `norm_tokens`; L55 `load_refs`; L60 `render`; L65 `speakers_line`; L69 `Bm25` (Plain BM25 over windows of segments of the whole library); L115 `own_items`; L120 `make_prompt`; L151 `cmd_packets`

### `eval/audit_report.py`

Agreement statistics and corrected set for the question audit.

L26 `load_reviews`; L37 `verdict`; L42 `overall`; L47 `kappa`; L58 `cmd_report`; L79 `apply_fix` (Apply a reviewer fix to the ORIGINAL draft item. A quote is only added if it lies inside the named segment); L121 `cmd_build`; L181 `cmd_build_v3` (Aditya's ruling (2026-12-16): disputed items follow reviewer 1 (GPT-6.3 Astra). R1 accept -> kept as is. R1 fixable -> R1 fix applied to the draft; used only if the script check passes, else removed (same rule as for the 'fixed' items). Input test_v2.jsonl, output test_v3.jsonl)

### `eval/audit_run_reviewer.py`

Run one reviewer over audit packets with `hermes chat` (host). Usage: python3 audit_run_reviewer.py <reviewer_name> <out.jsonl> <workers> <hermes chat provider/model args...> Reads eval/questions/audit/work/packets.jsonl next to this script's repo; skips ids already in out.jsonl. Each line of out: {"id","reviewer","model_args","raw","parsed"|null,"secs","error"?}

L31 `parse`; L42 `work`

### `eval/build_library.py`

Choose the ~60-meeting AMI test library and prepare its reference data and audio.

L38 `qmsum_ids`; L46 `misd_ids`; L57 `ami_ids`; L61 `select`; L92 `cmd_select`; L100 `cmd_prepare`; L126 `cmd_doc` (Write eval/data/LIBRARY.md from library.json, the references and eval/questions/test_v1.jsonl)

### `eval/build_own_questions.py`

Verify the AI-drafted own questions against the AMI reference, then write eval/questions/own_questions.jsonl and merge with the public set into eval/questions/retrieval_dev.jsonl.

L27 `norm`; L32 `load_drafts`; L39 `main`

### `eval/build_public_questions.py`

Build the public part of eval/questions/retrieval_dev.jsonl.

L33 `tokens`; L39 `role_streams`; L49 `align_segments` (segs: [{'speaker': role name, 'text': str}] -> per segment {'start','end','frac'} or None); L82 `merge`; L92 `span_times` (Return (intervals, share of tokens aligned) for index ranges (inclusive)); L105 `build`

### `eval/build_test_questions.py`

Build eval/questions/test_v1.jsonl: public (QMSum, MISeD) + own AI-drafted questions, all checked by script.

L53 `norm`; L58 `library_ids`; L62 `Refs`; L77 `locate` (Return (segment, error)); L98 `neutralise_pronouns` (AMI role labels do not give gender and the drafts must not guess it: gendered pronouns that refer to a speaker are replaced. With exactly one role in the answer the pronoun becomes that role; otherwise 'the same speaker'); L118 `check_item`; L246 `check_files`; L261 `cmd_check`; L270 `cmd_build`

### `eval/calib_sample.py`

Stage 5 calibration sample: 100 qwen3.5:9b k5 answers, stratified, for Aditya's hand labels. Strata (fixed seed): answerable+answered 50, answerable+refused 15, unanswerable+answered 20, unanswerable+refused 15 (if a stratum is short, the rest is filled from answerable+answered). Out: eval/results/final/calibration/sample.json (ids, strata), LABEL_SHEET.md (what to read), labels.csv (to fill in). Run: AQA_STAGE=final python3 eval/calib_sample.py

L28 `main`

### `eval/evidence_pilot/cloud_data/answer.py`

Answer generation: prompt with numbered chunks, local LLM call, JSON parse.

L37 `fmt_time`; L42 `build_user_prompt` (Numbered passages in one delimited block, then the question); L54 `LLMResult`; L62 `parse_json_output` (Parse the model reply. Accepts a bare object, a fenced block or an object inside other text); L85 `OllamaLLM` (Ollama chat client. Streaming, so time to first token is measured. Thinking is off); L150 `_evidence_answer`; L172 `generate_answer` (Run the baseline or evidence-first variant in one model call)

### `eval/evidence_pilot/collect.py`

Wait for both approved pilot runs, then download and score without model calls.

L12 `kaggle`

### `eval/evidence_pilot/kernel/run.py`

Matched two-arm pilot. Runs on Kaggle or under the laptop fan wrapper.

L18 `get`; L23 `pull_and_serve`; L49 `run_lane`; L80 `main`

### `eval/evidence_pilot/pack.py`

Pack only existing Stage 4 development passages for the refusal pilot.

### `eval/evidence_pilot/score.py`

Validate pilot outputs and summarize paired refusal and laptop latency.

L21 `load`; L38 `interval`; L42 `main`

### `eval/fetch_library_audio.py`

Download the Mix-Headset audio of every library meeting (retries; the Edinburgh mirror answers HTTP 503 often).

L20 `complete`; L30 `fetch`

### `eval/final_score.py`

Score frozen Stage-5 artifacts offline. Run with the project Python.

L18 `records`; L23 `unique`; L30 `output`; L34 `summary`; L56 `agreement`; L67 `group`; L72 `latency`; L77 `calibration`; L120 `main`

### `eval/kaggle_gen/collect_stage5.py`

Collect completed Stage 5 Kaggle jobs, without mixing laptop outputs.

L7 `call`; L14 `collect`

### `eval/kaggle_gen/judge_kernel/run.py`

Kaggle kernel: second answer judge = google/gemma-4-31B-it, NF4 4-bit, 2x T4, greedy. One call per calibration item. Input judge_items_<SHARD>.jsonl (dataset). Output /kaggle/working/judge_gemma.jsonl + run_info.json.

### `eval/kaggle_gen/judge_kernel_s0/run.py`

Kaggle kernel: second answer judge = google/gemma-4-31B-it, NF4 4-bit, 2x T4, greedy. One call per calibration item. Input judge_items_<SHARD>.jsonl (dataset). Output /kaggle/working/judge_gemma.jsonl + run_info.json.

### `eval/kaggle_gen/judge_kernel_s1/run.py`

Kaggle kernel: second answer judge = google/gemma-4-31B-it, NF4 4-bit, 2x T4, greedy. One call per calibration item. Input judge_items_<SHARD>.jsonl (dataset). Output /kaggle/working/judge_gemma.jsonl + run_info.json.

### `eval/kaggle_gen/kernel/run.py`

Kaggle kernel: Stage 5 answer generation (quality runs) on 2x T4 with Ollama. GPU 0 (port 11434): qwen3.5:9b k5. GPU 1 (port 11435): ministral-3:8b k5. Same prompt code as the app (answer.py from the dataset), thinking off, temperature 0, num_ctx 8192, max 512 tokens. Output /kaggle/working/gen_<model>_k<k>.jsonl (same record format as the laptop) and run_info.json (model digests, versions).

L44 `tags`; L49 `Hit`; L61 `run`; L81 `lane0`

### `eval/kaggle_gen/kernel_k8/run.py`

Kaggle kernel: Stage 5 answer generation (quality runs) on 2x T4 with Ollama. Second kernel: qwen3.5:9b k8 only, rows split over GPU 0 and GPU 1 (runs in parallel with kernel 1). Same prompt code as the app (answer.py from the dataset), thinking off, temperature 0, num_ctx 8192, max 512 tokens. Output /kaggle/working/gen_<model>_k<k>.jsonl (same record format as the laptop) and run_info.json (model digests, versions).

L44 `tags`; L49 `Hit`; L61 `run`; L82 `lane`

### `eval/kaggle_gen/pack.py`

Pack the Stage 5 generation inputs for Kaggle: questions + top-8 reranked hits + audioqa/answer.py. Run (host): AQA_STAGE=final .venv/bin/python -I eval/kaggle_gen/pack.py -> eval/kaggle_gen/data/

### `eval/langchain_ab/gen/pack.py`

Pack the generation A/B inputs for a private Kaggle dataset and kernel.

### `eval/langchain_ab/gen/run.py`

LangChain A/B generation test (PLAN.md, rows R3 and R4).

L25 `get`; L30 `serve_cloud`; L59 `arms_for`; L71 `run_lane`; L107 `main`

### `eval/langchain_ab/offline.py`

R1 and R2 offline checks (no model calls) on saved prompts and saved model outputs.

L20 `Hit`; L26 `load_rows`; L30 `main`

### `eval/langchain_ab/probe_r7.py`

Quick check: does the LangChain cross-encoder (R7 setup) score pairs like the current reranker?

### `eval/langchain_ab/score.py`

Score the LangChain A/B runs against the rules in PLAN.md -> eval/langchain_ab/RESULTS.json (+ printed summary).

L21 `ci`; L27 `paired_quantile`; L35 `latency_equal`; L40 `load_preds`; L49 `main`

### `eval/langchain_ab/search_ab.py`

LangChain A/B retrieval test on the laptop (PLAN.md rows R5-R9 and R11), development questions only.

L44 `segments`; L48 `turn500`; L53 `split_chunks`; L70 `build_store`; L79 `free`; L84 `ranked`; L88 `FnRetriever`; L95 `main`

### `eval/langchain_ab/smoke_control.py`

Control for smoke_pipeline.py: same memory state (reranker on the GPU), old HTTP client, same question.

### `eval/langchain_ab/smoke_pipeline.py`

Real end-to-end check of the LangChain Pipeline on the laptop (5 development questions).

### `eval/library_retrieval.py`

Retrieval re-test on the 60-meeting library: one SQLite store holds ALL recordings; every search runs over the whole library.

L54 `library_ids`; L58 `load_segments`; L62 `load_questions`; L66 `db_path`; L70 `make_chunks`; L78 `phase_index`; L145 `phase_queries`; L170 `overlap`; L174 `places_of` (Gold places as (recording, start, end). Own questions: their places. Public: every gold interval is a place of its own, but the question counts as answered when ANY interval is hit (public spans are fragments of one topic)); L182 `required_places` (List of places; each place is a list of alternative intervals (any one hit covers the place)); L189 `covers`; L193 `gold_coverage`; L209 `question_metrics`; L249 `auroc`; L257 `pct`; L262 `chunk_table`; L269 `n_relevant_chunks`; L276 `scope_of`; L282 `search`; L295 `phase_eval`; L369 `main`

### `eval/library_retrieval_report.py`

Write eval/results/RETRIEVAL_LIBRARY.md from eval/results/library/*.json and eval/questions/test_v1.jsonl.

L41 `f`; L45 `mean`; L50 `auroc`; L57 `pctl`; L61 `load`; L70 `sel` (Scored answerable questions: gold span known (12 public answerable questions could not be aligned to AMI time)); L75 `unique_text`; L79 `is_pub`; L83 `main`

### `eval/library_speech_score.py`

Score the speech pipeline on the whole library (WER, cpWER, speaker accuracy, DER) and append a section to SPEECH.md.

L29 `pct`; L33 `main`

### `eval/library_transcribe.py`

Transcribe every library meeting with the decided speech stack (Cohere Transcribe 2.0 + Nemotron-3-Diarization).

L33 `main`

### `eval/longctx_eval.py`

Long context (whole transcript in the prompt) vs retrieval (top-k chunks) with qwen3.5:9b in Ollama.

L43 `fmt_time`; L47 `transcript_text`; L51 `chunk_text`; L55 `cpu_package_c`; L63 `wait_cool` (Thermal rule: no heavy call while the CPU package is above `limit` degrees C); L70 `chat`; L90 `unload`; L96 `timing`; L104 `phase_vram`; L132 `pick_rag_config` (Best MRR among non-reranked configs with at most 1300 words in the top 5 (data-driven, see RETRIEVAL.md)); L139 `subset`; L148 `ctx_for`; L155 `phase_answers`; L192 `phase_judge`; L228 `phase_prepare` (CPU only. Build every prompt (LC and RAG) for the subset. The prompts go to Kaggle (`eval/kaggle_longctx/run.py`)); L255 `phase_summarize` (Read the Kaggle answers (`longctx_answers_kaggle.json`), compute refusal and correctness, write `longctx_answers.json`); L277 `phase_latency` (Laptop: time the same LC and RAG prompts (cold start each) for one answerable question per meeting. No judge); L299 `main`

### `eval/prepare_audio.py`

Write eval/data/audio/<meeting>.wav from the cached AMI parquet export (offline).

L19 `main`

### `eval/prepare_data.py`

Build the AMI evaluation data: reference transcripts, RTTM, and audio.

L44 `manual_dir`; L57 `speaker_roles`; L68 `_join`; L78 `load_words` (Return word list (incl. punctuation flagged) and nite:id -> index); L103 `build_reference`; L157 `write_rttm` (One RTTM turn per reference segment (word-boundary start/end)); L170 `fetch_audio_mirror`; L184 `fetch_audio_hf` (Match HF diarizers-community/ami ihm/test rows to meetings); L224 `main`

### `eval/questions/audit/kaggle/run.py`

Kaggle kernel: reviewer 2 = google/gemma-4-31B-it (open weights), bitsandbytes NF4 4-bit, on 2x T4 with transformers. Why not vLLM: on 2x T4 only ~2.6 GiB per GPU is left for KV cache after the 4-bit weights, i.e. ~6k tokens (measured), but packets are 3k-50k tokens. Greedy decoding (temperature 0). Input /kaggle/input/*/packets.jsonl. Output /kaggle/working/reviewer_gemma.jsonl, run_info.json. Shortest packets first; stops cleanly at TIME_LIMIT seconds; items not done are listed in run_info.json.

L39 `parse_ok`

### `eval/questions/audit/kaggle_k0/run.py`

Kaggle kernel: reviewer 2 = google/gemma-4-31B-it (open weights), bitsandbytes NF4 4-bit, 2x T4, transformers, greedy. Compact map-reduce packets (packets_gemma_<SHARD>.jsonl): map = passage reader, reduce = rubric verdict. Output /kaggle/working/reviewer_gemma.jsonl and run_info.json. Stops cleanly at TIME_LIMIT; unfinished ids go to run_info.json.

L37 `gen`; L46 `parse_ok`; L55 `safe_gen` (prompt_fn(scale): prompt text; on CUDA OOM retry with a shorter prompt (scale 1.0 -> 0.6 -> 0.35))

### `eval/questions/audit/kaggle_k1/run.py`

Kaggle kernel: reviewer 2 = google/gemma-4-31B-it (open weights), bitsandbytes NF4 4-bit, 2x T4, transformers, greedy. Compact map-reduce packets (packets_gemma_<SHARD>.jsonl): map = passage reader, reduce = rubric verdict. Output /kaggle/working/reviewer_gemma.jsonl and run_info.json. Stops cleanly at TIME_LIMIT; unfinished ids go to run_info.json.

L37 `gen`; L46 `parse_ok`; L55 `safe_gen` (prompt_fn(scale): prompt text; on CUDA OOM retry with a shorter prompt (scale 1.0 -> 0.6 -> 0.35))

### `eval/questions/audit/kaggle_smoke/run.py`

Kaggle kernel: reviewer 2 = google/gemma-4-31B-it (open weights), bitsandbytes NF4 4-bit, 2x T4, transformers, greedy. Compact map-reduce packets (packets_gemma_<SHARD>.jsonl): map = passage reader, reduce = rubric verdict. Output /kaggle/working/reviewer_gemma.jsonl and run_info.json. Stops cleanly at TIME_LIMIT; unfinished ids go to run_info.json.

L37 `gen`; L46 `parse_ok`; L55 `safe_gen` (prompt_fn(scale): prompt text; on CUDA OOM retry with a shorter prompt (scale 1.0 -> 0.6 -> 0.35))

### `eval/questions/audit/work/_len.py`

### `eval/questions/own_drafts.py`

AI-drafted own questions. Each question has a quote and an approximate time.

### `eval/retrieval_eval.py`

Retrieval experiments: chunker x method x embedder on the 4 AMI meetings (ASR transcripts).

L39 `make_chunks` (Chunks of recording `rec` and the texts to embed/index (header variant: text with a context header)); L57 `load_segments`; L61 `load_questions`; L65 `db_path`; L69 `emb_path`; L74 `VramSampler` (Polls nvidia-smi for the used GPU memory (MiB). Peak = max over samples); L106 `phase_index`; L174 `phase_query`; L192 `overlap`; L196 `is_relevant`; L200 `gold_coverage` (Share of gold seconds that lie inside the union of the hit intervals); L217 `budget_recall` (1 when a relevant chunk lies in the shortest ranked prefix that holds at least `budget_words` words); L229 `question_metrics`; L237 `aggregate`; L248 `auroc` (P(score of a random answerable question > score of a random unanswerable one); ties count 0.5); L256 `pct`; L261 `open_stores`; L265 `run_method`; L271 `phase_eval`; L363 `phase_rerank`; L409 `phase_vram` (VRAM probe: model load, then batches of 512-token inputs. Isolates the embedder from the indexing run); L434 `main`

### `eval/retrieval_report.py`

Make eval/results/RETRIEVAL.md from the JSON files in eval/results/retrieval/. Numbers only: no choice is made here.

L16 `load`; L21 `table`; L27 `f2`; L31 `main`

### `eval/speech_eval.py`

Speech evaluation: quality (WER, cpWER, DER) and latency of the speech pipeline.

L36 `transcript_dir`; L40 `make_transcriber`; L52 `cmd_run`; L101 `cmd_asr_once` (One process, one batch size: load the ASR, run IS1009a twice, record time and peak VRAM); L133 `cmd_threshold` (Nemotron speaker threshold sweep. The model runs once per meeting; the stored ASR words are aligned again with the turns of each threshold, then scored like any other run); L166 `_ref`; L170 `_hyp_annotation_from_words`; L177 `score_one`; L215 `_pool` (Pool the meetings: errors and reference seconds are summed, then divided); L237 `cmd_score`; L250 `pct`; L254 `_runs`; L259 `cmd_report`; L354 `main`

### `eval/speech_metrics.py`

Speech metrics: normalised WER, cpWER and DER. Pure functions, no GPU.

L16 `_normalizer` (Whisper English text normaliser (lower case, numbers, spelling, removes uh/um/hmm/mm)); L25 `normalise` (Text -> list of normalised words); L30 `edit_counts` (Word-level edit counts between two word lists); L50 `wer`; L54 `cpwer` (Concatenated minimum-permutation WER); L79 `token_stream` ((word, start, end, speaker) items -> normalised tokens, each keeping time and speaker); L91 `speaker_accuracy` (Word-level speaker accuracy); L111 `deletion_profile` (Which reference tokens are not matched (deleted or replaced), and how many of them overlap in time with a word of another reference speaker); L140 `read_rttm` (RTTM file -> pyannote Annotation); L155 `annotation_from_turns`; L165 `der` (Diarization error rate (pyannote.metrics). ``collar`` is the total width removed around each reference boundary (pyannote.metrics convention). Overlapped speech is scored)

### `eval/thermal.py`

CPU temperature guard (Aditya's rule): pause at a CPU package temperature >= 95 C, resume at <= 90 C.

L12 `cpu_package_c` (Package temperature in C from the coretemp hwmon, None when it cannot be read); L29 `guard` (Block while the CPU is at or above PAUSE_C until it falls to RESUME_C. Returns seconds paused in this call); L48 `paused_total`

### `eval/ttfc_eval.py`

Stage 5: time to first chat (TTFC) for new 10-30 min recordings, end to end, on the laptop.

L41 `ollama_ps`; L46 `main`

### `eval/turn_id_pilot/cloud_data/answer.py`

Answer generation: prompt with numbered chunks, local LLM call, JSON parse.

L37 `fmt_time`; L42 `build_user_prompt` (Numbered passages in one delimited block, then the question); L54 `LLMResult`; L62 `parse_json_output` (Parse the model reply. Accepts a bare object, a fenced block or an object inside other text); L85 `OllamaLLM` (Ollama chat client. Streaming, so time to first token is measured. Thinking is off); L150 `_evidence_answer`; L181 `_turn_context`; L196 `generate_answer` (Run the selected answer variant in one model call)

### `eval/turn_id_pilot/collect.py`

Wait for both approved pilot runs, then download and score without model calls.

L12 `kaggle`

### `eval/turn_id_pilot/kernel/run.py`

Matched two-arm pilot. Runs on Kaggle or under the laptop fan wrapper.

L19 `get`; L24 `pull_and_serve`; L51 `run_lane`; L100 `main`

### `eval/turn_id_pilot/pack.py`

Pack only existing Stage 4 development passages for the refusal pilot.

### `eval/turn_id_pilot/score.py`

Validate pilot outputs and summarize paired refusal and laptop latency.

L21 `load`; L38 `interval`; L42 `main`

## tests

### `tests/app/__init__.py`

### `tests/app/add_ffmpeg.py`

### `tests/app/app_helpers.py`

L6 `wait_for`

### `tests/app/check_install.py`

L17 `fake_card`; L31 `install`; L40 `main`

### `tests/app/check_models.py`

L15 `PrintingBus`; L27 `gpu_memory_mib`; L32 `main_memory_mib`; L43 `wait`; L51 `main`

### `tests/app/conftest.py`

L22 `paths`; L29 `make_engine`; L38 `client`; L44 `tone`

### `tests/app/conftest_tone.py`

L7 `write_tone`

### `tests/app/fake_models.py`

L29 `timed`; L35 `FakeHost`; L103 `models_main`; L114 `download_main`; L127 `FakeRuntime`

### `tests/app/serve_fake.py`

L9 `main`

### `tests/app/test_deletion.py`

L19 `words`; L24 `meeting`; L33 `fill`; L41 `add`; L52 `unpacked`; L65 `holding`; L71 `assert_searchable`; L82 `library`; L88 `test_deleted_recording_leaves_no_text_in_any_file`; L102 `test_deleted_item_leaves_no_text_in_any_file`; L123 `test_many_small_changes_leave_no_deleted_text`; L139 `old_library`; L164 `check_cleaned`; L171 `clean`; L177 `marked`; L182 `test_old_library_is_cleaned_once`; L194 `test_cleaning_that_stops_in_the_middle_loses_nothing`; L217 `test_engine_cleans_an_old_library_and_goes_on_when_the_disk_is_full`; L239 `test_recording_deleted_while_it_is_indexed_again_stays_deleted`; L274 `test_delete_leaves_a_running_answer_alone`; L301 `test_library_of_the_first_version_is_cleaned`

### `tests/app/test_desktop.py`

L18 `config`; L26 `systemctl`; L44 `test_autostart_uses_a_user_service_where_the_session_has_one`; L58 `test_autostart_uses_the_folder_elsewhere`; L69 `test_autostart_command`; L79 `test_autostart_on_windows`; L86 `test_autostart_through_the_page`; L101 `test_no_tray_does_not_stop_the_application`; L107 `session_bus`; L116 `Desktop`; L155 `test_tray_icon_and_menu`

### `tests/app/test_downloads.py`

L19 `serve`; L51 `fake_ollama`; L56 `test_a_second_ollama_without_the_model_does_not_block_the_library`; L63 `test_a_download_without_a_network_says_so`; L75 `test_an_answer_model_download_that_ends_early_is_an_error`; L81 `test_a_model_without_tokenizer_files_is_not_complete`; L87 `test_own_copy_starts_when_the_other_server_has_no_model`; L108 `test_answer_model_download_that_finishes`

### `tests/app/test_engine.py`

L21 `enough_disk_space`; L26 `started`; L40 `missing_from`; L44 `test_setup_downloads_what_is_missing`; L53 `test_failed_setup_can_continue`; L64 `test_unsupported_computer_runs_no_jobs`; L73 `test_interrupted_import_starts_again`; L91 `test_new_recording_does_not_wait_for_early_loading`; L103 `test_worker_process_stops`; L111 `add_file`; L118 `test_database_error_pauses_the_work_and_does_not_end_it`; L135 `test_full_disk_fails_the_recording_and_the_work_continues`; L164 `test_question_fails_when_its_answer_cannot_be_saved`; L178 `test_engine_stops_while_it_waits_for_the_library`; L191 `test_crash_on_a_full_disk_is_explained`; L199 `test_answer_that_takes_too_long_is_stopped`; L213 `test_search_index_is_made_again`; L237 `test_search_index_is_made_again_without_a_question`; L251 `test_search_index_that_disappears_while_the_application_runs`; L263 `test_files_that_no_recording_uses_are_removed`; L272 `test_setup_can_pause_and_continue`; L286 `test_only_questions_with_an_answer_are_suggested`; L301 `test_correction_during_indexing_is_not_lost`; L326 `test_stop_while_questions_are_suggested_keeps_them_for_later`

### `tests/app/test_parts.py`

L42 `transcript`; L47 `fill`; L53 `test_index_replace_and_remove`; L70 `test_failed_write_changes_nothing`; L80 `test_playback_starts_at_the_supporting_line`; L86 `test_quote_ends_with_a_full_sentence`; L93 `test_playback_on_a_real_meeting`; L100 `test_estimate_counts_down_and_learns`; L118 `test_database_refuses_a_newer_library`; L129 `test_deleting_a_recording_deletes_open_questions_about_it`; L143 `test_refusal_reasons`; L147 `FakeSpeechModel`; L169 `host`; L180 `run`; L187 `wav`; L197 `test_speech_models_are_never_loaded_together`; L207 `test_smaller_batches_after_out_of_memory`; L217 `test_file_without_speech`; L223 `test_out_of_memory_detection`; L228 `test_peaks_of_silence`; L233 `test_graphics_card_check`; L246 `test_settings_of_the_computer_cannot_turn_tracing_on`; L257 `test_a_proxy_never_gets_the_requests_to_the_answer_model`; L265 `test_graphics_card_list`; L271 `Response`; L286 `test_download_continues_and_checks_the_file`; L309 `add_tokenizer`; L314 `test_speaker_model_needs_no_tokenizer`; L321 `test_repository_is_ready_only_when_all_weights_are_there`; L333 `test_model_in_the_cache_is_found_without_a_network`; L349 `test_not_enough_disk_space`; L354 `test_own_answer_server_does_not_collect_memory`; L373 `test_no_server_runs`; L380 `test_start_stop_and_remove`; L396 `test_menu_entry`; L406 `WordTokenizer`; L412 `KeepOrder`; L421 `asking`; L446 `test_prompt_that_fits_is_sent`; L453 `test_prompt_that_is_too_long_is_an_error_and_is_not_sent`; L460 `test_prompt_limit_leaves_room_for_the_answer`; L472 `test_full_disk_is_explained`; L488 `test_full_disk_in_the_model_process_is_explained`; L503 `test_library_that_cannot_be_opened_is_explained`; L508 `test_old_library_gets_the_new_column`; L524 `test_full_card_while_speakers_are_found_does_not_repeat_the_transcription`; L535 `test_damaged_index_is_not_kept_open`; L547 `test_index_finds_recordings_that_need_new_passages`; L561 `FakeEmbedding`; L577 `test_transcript_is_indexed`; L586 `test_index_with_a_full_card_is_explained`; L593 `test_question_models_load_once_and_report_a_failure`; L613 `browser`; L622 `test_failed_start_from_the_menu_is_shown_in_the_browser`; L639 `test_library_folder_that_cannot_be_made_is_explained`; L650 `solo`; L663 `test_prompt_fits_for_every_length_and_scope`; L677 `spoken`; L688 `test_corrected_words_keep_their_times`; L698 `test_corrected_line_without_word_times`; L703 `test_lines_of_an_old_library_can_be_searched`; L712 `test_sample_covers_the_whole_recording`; L720 `test_suggested_questions_claim_nothing`

### `tests/app/test_server.py`

L24 `upload`; L30 `library`; L34 `add_recording`; L40 `ask`; L46 `finished`; L54 `test_add_ask_and_play`; L76 `test_answer_that_is_not_in_the_recording`; L83 `test_broken_model_output_is_an_error_not_a_refusal`; L89 `test_same_file_is_added_once`; L96 `test_question_goes_before_waiting_recordings`; L108 `test_cancel_running_recording_leaves_nothing_behind`; L118 `test_cancel_running_question`; L127 `test_worker_crash_fails_the_job_and_the_next_job_works`; L137 `test_out_of_memory_is_explained`; L143 `test_broken_graphics_driver_state_does_not_fail_later_jobs`; L150 `test_unreadable_file_can_be_removed`; L157 `test_bad_uploads_are_refused`; L162 `test_file_names_never_become_paths`; L169 `test_rename_speaker`; L179 `test_ask_about_several_recordings_and_delete_one`; L195 `test_question_needs_known_recordings`; L209 `test_other_web_sites_are_refused`; L214 `test_own_page_is_accepted`; L220 `test_tone_helper_makes_different_files`; L226 `test_half_a_file_is_added_with_a_warning`; L238 `test_complete_file_has_no_warning`; L243 `test_file_names_keep_other_alphabets`; L250 `test_all_audio_tracks_are_mixed`; L262 `test_cancel_while_the_file_is_read_leaves_nothing`; L273 `test_answer_without_a_valid_citation_is_not_shown`; L280 `test_delete_a_recording_while_a_question_about_it_runs`; L290 `test_try_a_failed_question_again`; L301 `test_rename_a_recording`; L308 `test_correct_a_line_changes_transcript_search_and_later_answers`; L327 `test_search_in_all_recordings`; L339 `test_notes_and_exports`; L357 `test_save_a_piece_of_sound`; L367 `test_question_without_an_answer_shows_the_closest_lines`; L376 `test_no_answer_in_several_recordings`; L383 `test_words_have_times`

### `tests/app/test_uninstall.py`

L16 `computer`; L31 `folder_of`; L35 `fill`; L40 `uninstall`; L47 `add_ollama_model`; L53 `test_lists_only_the_models_of_the_app_that_are_there`; L64 `test_missing_folders`; L72 `test_folder_that_cannot_be_read`; L85 `test_unreadable_folder_is_reported_without_a_size`; L96 `test_answer_engine_in_the_library_is_named`; L102 `test_answer_model_in_the_own_ollama`; L107 `test_answer_model_in_a_chosen_ollama_folder`; L113 `test_own_ollama_whose_models_are_not_seen`; L119 `test_uses_the_chosen_model_cache`

### `tests/app/test_versions.py`

L20 `Answers`; L32 `no_ollama`; L38 `own_copy`; L45 `starts`; L64 `test_versions_are_compared_as_numbers`; L70 `test_setup_offers_the_engine_when_the_only_server_is_too_old`; L80 `test_own_copy_is_used_next_to_an_old_server`; L96 `test_an_old_program_on_the_path_is_not_used`; L111 `test_a_program_that_does_not_run_is_not_used`; L116 `test_an_old_server_of_the_app_is_replaced`; L132 `test_an_old_server_that_cannot_be_stopped_is_not_used`; L142 `test_only_the_server_that_the_app_started_is_stopped`; L154 `test_another_answer_model_gives_one_warning_and_no_block`; L170 `snapshot`; L180 `cache`; L186 `test_only_the_pinned_revision_is_ready`; L198 `test_speech_models_load_the_pinned_revision_offline`; L205 `test_size_and_download_ask_for_the_pinned_revision`; L219 `test_search_and_ranking_load_the_pinned_revision`

### `tests/conftest.py`

L18 `write_tone_wav` (A quiet 440 Hz tone: input in a format that ingest must convert); L36 `settings`

### `tests/fake_chat.py`

A LangChain ChatOllama whose ollama client is replaced by a recorder (no server needed).

L5 `Recorder` (Stands in for the ollama client inside ChatOllama: records each request, streams `text` back); L19 `fake_chat`

### `tests/test_align.py`

L5 `W`; L9 `speakers`; L13 `test_word_takes_speaker_with_most_overlap`; L19 `test_overlap_rule_exact`; L25 `test_overlapped_speech_uses_total_overlap_per_speaker`; L31 `test_long_early_turn_still_found`; L37 `test_word_in_gap_takes_nearest_turn_within_limit`; L43 `test_word_far_from_any_turn_copies_previous_speaker`; L49 `test_far_first_word_takes_next_label`; L54 `test_no_turns_uses_default_speaker`; L58 `test_zero_length_word_inside_turn`; L62 `test_input_words_are_not_changed`; L68 `test_relabel_in_order_of_first_word`; L73 `test_segments_break_on_speaker_change_pause_and_cap`; L85 `test_segment_breaks_after_sentence_end_only_when_long_enough`; L95 `test_align_end_to_end_every_word_has_speaker_and_time`; L105 `spoken`; L109 `test_late_border_goes_back_to_the_speaker_of_the_sentence`; L114 `test_early_border_and_stray_word_inside_a_sentence`; L119 `test_sentence_without_a_clear_main_speaker_does_not_change`; L124 `test_short_reply_and_long_pause_keep_their_speaker`; L130 `test_repair_keeps_every_word_and_time`

### `tests/test_answer.py`

L13 `hit`; L18 `FakeReranker`; L26 `test_parse_json_variants`; L36 `test_parse_citation_forms`; L49 `test_verify_keeps_valid_drops_invalid`; L60 `test_verify_refusals`; L74 `test_verify_score_floor`; L82 `test_prompt_numbers_chunks_and_marks_data`; L90 `make_store`; L104 `test_pipeline_answer_with_citation_and_timings`; L119 `test_pipeline_refuses_when_model_says_so_and_on_bad_citation`; L129 `test_pipeline_no_hits_skips_llm`; L136 `test_pipeline_reranker_floor_and_order`

### `tests/test_context.py`

L9 `turn`; L13 `solo_hits` (A talk with one speaker, 170 words a minute, as search results in time order); L21 `test_sixty_minutes_of_one_speaker_give_text_inside_the_budget`; L28 `test_a_passage_over_the_budget_is_an_error_and_not_an_empty_context`; L35 `test_overlapping_passages_do_not_repeat_text`; L42 `test_blocks_name_the_speaker_and_use_the_name_of_the_user`; L48 `test_listener_sounds_go_but_a_reply_to_a_question_stays`

### `tests/test_diarizer_option.py`

L8 `test_default_is_nemotron`; L12 `test_pyannote_option`; L16 `test_env_override`; L21 `test_unknown_name_fails`

### `tests/test_evidence_first.py`

L9 `Capture`; L19 `test_evidence_is_requested_before_answer_in_one_call`; L32 `test_evidence_first_refuses_when_quote_is_not_in_named_passage`

### `tests/test_ingest.py`

L37 `test_safe_filename`; L41 `test_safe_filename_never_has_separator_or_is_empty`; L47 `test_safe_filename_length_keeps_extension`; L53 `test_extension_check`; L61 `test_recording_id_format`; L70 `test_hash_depends_on_content_not_name`; L78 `test_rejects_missing_empty_and_wrong_type`; L91 `test_rejects_file_over_size_limit`; L98 `test_ffmpeg_missing_gives_clear_error`; L107 `test_converts_to_16k_mono_and_caches`; L122 `test_hostile_name_is_not_used_as_path_or_option`; L132 `test_garbage_with_audio_extension_is_rejected_and_leaves_no_file`; L141 `test_duration_limit`; L149 `ffmpeg`; L162 `make`; L169 `big`; L176 `test_a_good_file_has_no_warning`; L183 `test_half_a_file_is_read_with_a_warning`; L196 `test_a_damaged_middle_gives_a_warning`; L206 `test_harmless_oddities_give_no_warning`; L223 `test_a_video_that_is_longer_than_its_sound_gives_no_warning`; L231 `test_a_full_disk_is_not_a_damaged_file`; L245 `strength`; L253 `test_all_tracks_are_mixed_and_keep_their_start`; L266 `test_loud_tracks_do_not_clip`; L275 `test_a_track_that_cannot_be_mixed_leaves_the_other_one_with_a_warning`; L284 `test_file_names_that_the_system_cannot_print_do_not_stop_the_import`

### `tests/test_lc.py`

LangChain versions of the question path must reproduce the current behaviour (eval/langchain_ab/PLAN.md).

L20 `hits`; L25 `Capture`; L34 `chat_with`; L38 `test_r1_prompt_template_renders_the_current_messages`; L46 `test_r1_prompt_template_handles_no_passages`; L53 `test_r2_parser_gives_the_same_checked_result`; L58 `test_r3_r4_send_the_same_request_and_return_the_same_answer`; L79 `test_r4_invalid_reply_becomes_none_like_the_current_parser`; L85 `Scorer`; L90 `library`; L103 `test_r5_r6_retriever_returns_the_reference_chunks_in_order` (Reference = the code before LangChain: hybrid search, then the reranker on the pool); L111 `test_retriever_without_reranker_keeps_the_search_order`; L117 `test_r12_pipeline_matches_the_code_before_langchain`

### `tests/test_library_metrics.py`

L8 `hit`; L17 `test_rank_metrics_and_ndcg`; L26 `test_word_budget_prefix`; L33 `test_all_places_needs_every_place`; L41 `test_public_question_one_place_any_interval`; L47 `test_auroc`; L53 `test_scope_of`

### `tests/test_library_questions.py`

L6 `make_refs`; L30 `item`; L36 `test_norm_drops_punctuation_underscores_and_braces`; L40 `test_locate_finds_unique_quote_near_time`; L50 `test_multi_place_ok_and_role_checked`; L65 `test_places_closer_than_60s_and_dev_meeting_rejected`; L78 `test_answer_roles_must_be_supported_by_quotes`; L88 `test_multi_turn_needs_three_lines_and_span`; L97 `test_cross_needs_two_meetings`; L110 `test_unanswerable_absent_terms_checked_over_whole_library`; L128 `test_neutralise_pronouns`

### `tests/test_metrics.py`

L8 `have_normaliser`; L19 `test_edit_counts`; L28 `test_normalisation_removes_fillers_and_case`; L34 `test_cpwer_matches_speakers_by_best_assignment`; L45 `test_cpwer_extra_hypothesis_speaker_counts_insertions`; L50 `test_der_perfect_and_confusion`; L63 `test_speaker_accuracy_counts_only_matched_words`; L71 `test_token_stream_drops_fillers_and_keeps_time`; L77 `test_deletion_profile_marks_overlap`

### `tests/test_retrieval.py`

L25 `segs`; L35 `test_segment_chunks_one_per_segment_with_turn`; L42 `test_merge_turns_joins_same_speaker`; L48 `test_turn_window_limit_and_overlap`; L64 `test_turn_window_without_overlap_has_no_repeats`; L70 `talk`; L74 `test_long_turn_is_cut_and_keeps_every_word_and_the_times`; L85 `test_one_segment_longer_than_the_limit_is_cut`; L94 `test_turns_below_the_limit_do_not_change`; L100 `test_fixed_window_sizes_overlap_and_times`; L112 `test_fixed_window_rejects_bad_overlap`; L117 `test_fixed_window_without_word_times`; L123 `test_header_text`; L129 `test_fts_query_is_safe`; L135 `build_store`; L144 `test_store_counts_and_bm25_filter`; L156 `test_dense_search_and_partition_filter`; L168 `test_rrf_math_and_order`; L183 `test_rrf_weights_change_order`; L192 `test_search_global_methods`; L201 `test_per_recording_merge_modes`; L220 `test_dim_mismatch_rejected`; L228 `test_rerank_with_scorer_orders_by_score`

### `tests/test_retrieval_eval.py`

L13 `hit`; L17 `test_overlap_and_relevance`; L27 `test_question_metrics_ranks`; L37 `test_gold_coverage_union`; L44 `test_budget_recall_counts_words`; L53 `test_auroc`; L60 `test_aggregate_empty_and_means`; L73 `test_question_set_shape`; L96 `test_own_quotes_found_in_reference`

### `tests/test_transcriber.py`

Transcriber with fake models (CPU only): stage order, progress, timings, output.

L9 `FakeASR`; L31 `FakeDiarizer`; L45 `test_transcribe_runs_stages_in_order_with_progress_and_timings`; L70 `test_ingest_error_stops_before_models_run`; L80 `test_same_file_gives_same_ids`

### `tests/test_transcript.py`

L9 `make`; L17 `test_json_round_trip_keeps_everything`; L24 `test_segment_ids_are_stable_for_the_same_input`; L28 `test_srt_format`; L37 `test_txt_format_and_renamed_speakers`; L46 `test_srt_never_has_zero_length_cue`; L52 `test_speakers_and_words_properties`; L58 `test_merge_unaligned_spreads_times_between_neighbours`; L66 `test_merge_unaligned_at_the_end_uses_chunk_end`; L72 `test_merge_unaligned_all_unaligned`

### `tests/test_turn_ids.py`

L9 `hits`; L18 `test_turn_ids_map_to_source_passages_in_one_call`; L28 `test_invalid_turn_ids_cannot_turn_into_a_citation`
