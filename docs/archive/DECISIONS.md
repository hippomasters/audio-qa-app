# Audio Q&A — Technical decisions with comparison matrices (DRAFT)

Status: for your decision. I give facts and my view. You decide.
Writing style: ASD-STE100.

Key to the "Source" column:
- **Verified** = I read it in official documentation or measured it on your laptop on 2026-12-09.
- **Estimate** = my engineering estimate. We must measure it before we rely on it.

---

## D1. App form — what the regular user gets

The question is: what does a person with no technical skill download, and what do they click?

| Criterion (user view) | A. Desktop app with installer | B. Local web app installed with one command | C. Local web app with an installer and a desktop icon | D. Docker image |
|---|---|---|---|---|
| What the user downloads | One file: `.exe` (Windows), `.dmg` (macOS), `.AppImage`/`.deb` (Linux) | Nothing. Types a command in a terminal | One installer file | Docker Desktop, then an image |
| Needs a terminal | No | Yes | No | Yes |
| Needs Python installed | No (inside the app) | No if we use `uv` (it gets Python); else yes | No (inside the installer) | No |
| How the user starts it | Icon in the Start menu / Dock | Command, then browser opens | Icon; a browser tab opens | Command, then browser |
| Looks like a normal app (own window) | Yes | No (browser tab) | No (browser tab) | No |
| Language model (Ollama) | Can be included, or app asks to install it | Separate install | Can be included, or installer installs it | Can be included in compose file |
| GPU use on Windows/Linux NVIDIA | Yes | Yes | Yes | Needs extra setup (NVIDIA container toolkit; WSL2 on Windows) |
| GPU use on macOS | Yes (if engines support Apple GPU) | Yes (same) | Yes (same) | No (Docker on macOS has no GPU access) |
| Download size for the user | Large (estimate 0.3–3 GB, depends on D2–D4 engine choice) | Same packages, downloaded by the command | Same as A | Large |
| Automatic updates | Possible (Tauri updater) | User runs the command again | Possible | User pulls new image |
| Antivirus / "unknown developer" warnings | Yes, unless we pay for code signing (Windows, macOS) | No | Yes, same as A | No |
| Work for us | Highest: build for 3 OSes, signing, CI | Lowest | Medium | Low |
| Same engine code in all options | Yes. The engine is the same FastAPI app. Only the "wrapper" changes. | | | |
| Source | Estimate (sizes); Verified (Docker on macOS has no GPU) | | | |

My view (you decide):
- For a regular user, **A (desktop app)** is the best. **C** is second.
- **D (Docker)** is for developers, not regular users.
- Because the engine is the same in all options, we can build **B first** (to develop and test), and then make **A or C** as the product. This is not extra work: B is a step inside A.

Important link to D2–D4: if all engines avoid PyTorch, the app is much smaller and easier to package for A and C (estimate: torch + CUDA is about 3–5 GB; the current `.venv` is 7.6 GB, verified).

**Your decision:** ____

---

## D2. Speaker detection (diarization)

| Criterion | A. sherpa-onnx (pyannote segmentation 3.0 as ONNX + speaker embedding model) | B. pyannote community-1 (user gets token) | C. pyannote community-1 (app gets the model, user needs no token) | D. pyannote 3.1 (current) |
|---|---|---|---|---|
| User needs Hugging Face account + token | No | Yes | No | Yes |
| Accuracy (DER, lower is better), AMI headset | Not published. We must measure | 17.0 % | 17.0 % | 18.8 % |
| Accuracy, AMI single distant mic (like a laptop mic) | Not published. We must measure | 19.9 % | 19.9 % | 22.7 % |
| Accuracy, VoxConverse (TV/YouTube talk) | Not published | 11.2 % | 11.2 % | 11.2 % |
| Needs PyTorch | No (ONNX Runtime) | Yes | Yes | Yes |
| Runs on Windows / macOS / Linux | Yes (official wheels; also Android, iOS) | Yes | Yes | Yes |
| GPU | Optional (CUDA). CPU is the main use | NVIDIA CUDA; Apple GPU (MPS) possible | same as B | same as B |
| Speed | Not measured yet | 31 s per 1 hour of audio on H100 GPU (official). Laptop: not measured | same as B | Laptop measured: 33 s for 12.6 min audio (RTX 4070, plus 45 s model load) |
| "Exclusive" mode (one speaker at a time, easy to match to words) | No | Yes | Yes | No |
| Licence | Apache-2.0 (code); segmentation-3.0 model MIT | Model CC-BY-4.0 | CC-BY-4.0 allows sharing with credit. **Must check the gate terms before we mirror it.** | MIT |
| Source | Verified (docs); accuracy not available | Verified (pyannote README benchmark, 2025-09) | Verified licence text; legal check open | Verified |

My view (you decide):
- **C** gives the best accuracy and no token for the user, if the licence check allows it.
- **A** gives the smallest and most portable app, but its accuracy is not known.
- Option: implement **A and C behind one interface**, measure both on the same test set, and then select. The evaluation stage gives the numbers.

**Your decision:** ____

---

## D3. Speech to text (ASR)

| Criterion | A. faster-whisper (CTranslate2) | B. HF transformers Whisper (current) | C. whisper.cpp | D. sherpa-onnx ASR (Whisper / other models as ONNX) |
|---|---|---|---|---|
| Needs PyTorch | No | Yes | No | No |
| Word timestamps (needed to match words to speakers) | Yes | Yes | Yes | Depends on model |
| NVIDIA GPU | Yes | Yes | Yes | Yes |
| Apple GPU | No (CPU on Mac) | Yes (MPS, can be slow) | Yes (Metal) | Partial |
| Models already on your laptop | base, tiny, large-v3 (verified) | whisper-base | none | none |
| Install | pip wheel | pip, large | compile or binaries; Python bindings less standard | pip wheel |
| Measured on your laptop | Not yet | 12.6 min audio: 240.6 s (per-turn, main) and 23 s (grouped, branch) | Not yet | Not yet |
| Source | Verified (docs, cache) | Verified (runs) | Verified (docs) | Verified (docs) |

My view: **A** for Windows and Linux. It is a good default. On Mac it uses CPU only; if Mac speed is important, **C** is better there.

**Your decision:** ____

---

## D4. Search index (where the app keeps the searchable transcript)

Size reference (estimate): 1 hour of speech is about 9,000 words, about 75 chunks of 120 words. 1,000 hours is about 75,000 chunks.

| Criterion | A. SQLite (FTS5 keyword search) + numpy (vector search) | B. Chroma (current) | C. LanceDB | D. SQLite + sqlite-vec extension |
|---|---|---|---|---|
| Separate server | No | No (embedded mode) | No | No |
| Keyword search (BM25) for names and exact words | Yes, built into SQLite | Limited in local mode (needs check) | Yes (full-text index) | Yes (FTS5) |
| Vector search | Yes (brute force; fast enough below about 100,000 chunks — estimate) | Yes (HNSW index) | Yes | Yes |
| Hybrid search (keyword + vector) | We write it (small code) | We write it | Built in | We write it |
| Extra install size | Very small (SQLite is in Python; numpy only) | Large (verified: pulls onnxruntime, opentelemetry, kubernetes client, etc. in old freeze) | Medium (Arrow) | Small, but extension is pre-1.0 |
| Telemetry | None | On by default (we turned it off) | Needs check | None |
| Files on disk | One `.db` file per library | Folder with several files | Folder | One `.db` file |
| Transcript, speakers, chats in the same database | Yes | No (separate) | Possible | Yes |
| Backup / delete one recording | Simple SQL | API calls | API calls | Simple SQL |
| Source | Verified (SQLite FTS5 docs); speed estimate | Verified (code, freeze) | Verified (docs); size estimate | Verified (docs) |

My view: **A**. One file holds everything; it is small, has no telemetry, and is easy to package. If a user has more than about 100,000 chunks, we can change to C or D later behind the same interface.

**Your decision:** ____

---

## D5. Language model runtime

| Criterion | A. Ollama (separate app) | B. llama.cpp server included in our app | C. Both: use Ollama if present, else included llama.cpp |
|---|---|---|---|
| User installs a second app | Yes | No | No |
| GPU support (NVIDIA, Apple, AMD) | Yes | Yes | Yes |
| Model download and management | Ollama does it | We write it | Mixed |
| Work for us | Lowest | High | Highest |
| Already on your laptop | Yes (qwen3.5:9b, verified) | No | — |

My view: **A for v1**. Consider **B** only if you select D1-A (desktop app) and want one installer.

**Your decision:** ____

---

## Decided

| Date | Decision |
|---|---|
| 2026-12-09 | UI: FastAPI and a small web page. |
| 2026-12-09 | D1: Ship a local web app first. It must not depend on the OS and must work without a GPU (CPU fallback). A real desktop application comes later. |
| 2026-12-09 | D2: Option C — pyannote community-1; the app gets the model so the user needs no token. Licence/gate-terms check is required before we mirror the model. |
| 2026-12-09 | D3, D4, D5: compare all options (user wants a comparison before choosing). |
