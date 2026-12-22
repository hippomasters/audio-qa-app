# Code map

Read this guide up to the line `<!-- files -->` before you open code. The part after it lists every function: search it, do not read it all. Then open only the function you need, at the line given there.

- **You know what you want to change:** use "Where to look" or "From the screen to the code".
- **You know a name:** `python scripts/code_map.py --find NAME` prints only the matching lines of this map.
- **After you change code:** run `python scripts/code_map.py`. It corrects line numbers, adds new functions as `TODO: describe`, drops deleted ones, and lists functions whose code changed so that you can correct their description. `--check` only reports.
- Tests and evaluation scripts: [docs/MAP_TESTS_EVAL.md](docs/MAP_TESTS_EVAL.md). Old code that nothing uses: `legacy/v1/`, `drafts/`.

References have the form `file:function`. The script checks that each one exists.

## The parts and how they connect

```text
Browser page (audioqa/app/web, React)
   |  HTTP /api/...  and one event stream /api/events
   v
Server process  = server.py (routes) + engine.py (one thread that runs one job at a time)
   |  pipe, one job at a time                         |  app.sqlite (database.py)
   v                                                  |  index.sqlite (delete only)
Model process   = worker.py + models.py --------------+  index.sqlite (write, search)
   |  calls the pipeline in audioqa/*.py              |  media/wav/<id>.wav (ingest.py)
   |  HTTP
   v
Ollama (answer model): port 11434 if one already runs, else the app starts its own on 47822
Download process = worker.py + downloads.py, only during setup
```

- All model code is in the model process, so a cancel is a stopped process (`process.py:WorkerProcess.stop`).
- The server process never loads a model.
- `audioqa/app/` is the application. The other files in `audioqa/` are the pipeline and do not import the application.
- `audioqa/app/static/` is the built page. Do not edit it; change `audioqa/app/web/src/` and build.

## Where to look

| To change | Start at |
|---|---|
| A web address or its checks | `server.py:create_app` |
| Order of jobs, cancel, retry, what happens after a failure | `engine.py:Engine._loop`, `engine.py:Engine._next`, `engine.py:Engine._fail`, `engine.py:Engine._settle`, `engine.py:Engine._pause` |
| Steps of a new recording | `engine.py:Engine._run_import`, then `models.py:ModelHost.transcribe` |
| Steps of a question | `engine.py:Engine._run_question`, then `pipeline.py:Pipeline.ask` |
| The prompt and its rules | `SYSTEM_PROMPT` in `audioqa/answer.py`, filled by `lc.py:prompt_vars` |
| Size of the passages | `CHUNKERS` in `chunking.py`, chosen in `models.py:ModelHost._add_to_index` |
| Search and ranking | `search.py:hybrid`, `models.py:StreamedReranker.score`, joined in `lc.py:retriever` |
| When the app refuses to answer | `verify.py:verify`, then `engine.py:outcome_of` for the text that the user sees |
| The quoted line and the time where playback starts | `locate.py:supporting_lines` |
| Who said a word | `align.py:assign_speakers` |
| Accepted files, limits, decoding, file names | `ingest.py:ingest`, `config.py:Settings`, `ingest.py:safe_filename` |
| What is stored | `MIGRATIONS` in `audioqa/app/database.py` (only add a new entry), `store.py:Store._init` |
| Time left | `estimate.py:Estimator` |
| Models to download | `downloads.py:items`, `downloads.py:repositories`, `ANSWER_MODEL` in `audioqa/app/ollama.py` |
| GPU memory use | `models.py:ModelHost.transcribe`, `models.py:ModelHost.prepare_answers`, `ollama.py:unload_models` |
| Error texts | `JobError` texts where they are raised; `UNEXPECTED`, `DISK_FULL` and `GPU_FULL` in `errors.py`; `TOO_LONG` in `models.py`; `CRASHED` and `KILLED` in `process.py`; refusals at the top of `engine.py` |
| Start, stop, port, second copy | `service.py:serve`, `service.py:start_in_background`, `service.py:stop` |
| Install and update | `install.sh:main`, `install.ps1:Test-Computer` |
| Colours, spacing, dark mode | `audioqa/app/web/src/styles.css` |

## From the screen to the code

| On the screen | Component | Call | Server | What it runs |
|---|---|---|---|---|
| Page opens | `App.tsx:App`, `live.ts:useLive` | `GET /api/state`, `/api/library`, `/api/events` | `server.py:create_app.events` | First listener also loads the question models: `engine.py:Engine.prepare` |
| Download, Continue | `Screens.tsx:SetupScreen` | `api.ts:api.startSetup` | `server.py:create_app.start_setup` | `engine.py:Engine._run_setup` → `worker.py:download_main` |
| Pause (setup) | `Screens.tsx:SetupScreen` | `api.ts:api.cancelSetup` | `server.py:create_app.cancel_setup` | `engine.py:Engine.cancel` |
| Add recording, or drop files | `Imports.tsx:AddButton`, `App.tsx:DropArea`, `uploads.ts:useUploads` | `api.ts:upload` | `server.py:create_app.add_import` | `engine.py:Engine.add_import` → `engine.py:Engine._run_import` |
| Progress and time left | `Imports.tsx:useImportStatus` | event `progress` | — | `engine.py:Engine._report`, `estimate.py:Estimator.remaining_s` |
| Try again (recording) | `Imports.tsx:ImportRow` | `api.ts:api.retryImport` | `server.py:create_app.retry_import` | `engine.py:Engine.retry_import` |
| Cancel or remove (recording) | `Imports.tsx:ImportRow` | `api.ts:api.removeImport` | `server.py:create_app.remove_import` | `engine.py:Engine.remove_import` |
| Choose a recording | `Header.tsx:Header` | none, address `#/recording/<id>` | — | `selection.ts:useSelection` |
| Recordings to search | `AskBox.tsx:AskBox.toggle` | none, sent with the question | — | becomes `question_scope` |
| Ask | `AskBox.tsx:AskBox.submit`, `Conversation.tsx:Conversation.ask` | `api.ts:api.ask` | `server.py:create_app.ask` | `engine.py:Engine.add_question` → `engine.py:Engine._run_question` |
| Answer, refusal, error | `QuestionItem.tsx:QuestionItem` | `api.ts:api.questions` | `server.py:create_app.questions` | `database.py:Database.questions` |
| Try again (question) | `Conversation.tsx:Conversation` (`onRetry`) | `api.ts:api.removeQuestion`, then `api.ts:api.ask` | two routes | a new question replaces the old one |
| Cancel or delete a question | `QuestionItem.tsx:QuestionItem` | `api.ts:api.removeQuestion` | `server.py:create_app.remove_question` | `engine.py:Engine.remove_question` |
| Quote and Play | `Evidence.tsx:Evidence` | `api.ts:api.recording`, audio address | `server.py:create_app.audio` | `player.ts:Player.playFrom`; the time comes from `locate.py:supporting_lines` |
| Show in transcript, Transcript | `TranscriptPanel.tsx:TranscriptPanel` | `api.ts:api.recording` | `server.py:create_app.recording` | `database.py:Database.transcript` |
| Waveform, speed, back 10 s | `Waveform.tsx:Waveform`, `TranscriptPanel.tsx:PlayerBar` | none | — | `player.ts:Player.seek`; bars from `models.py:loudness_peaks` |
| Rename a speaker | `Speakers.tsx:NameInput` | `api.ts:api.renameSpeaker` | `server.py:create_app.rename_speaker` | `database.py:Database.set_speaker_name` |
| Delete this recording | `Header.tsx:Header.remove` | `api.ts:api.deleteRecording` | `server.py:create_app.delete_recording` | `engine.py:Engine.delete_recording` |
| Quit Audio Q&A | `Header.tsx:Header` | `api.ts:api.quit` | `server.py:create_app.quit_application` | `service.py:serve` ends, `engine.py:Engine.stop` |
| "Cannot run on this computer" | `Screens.tsx:UnsupportedScreen` | `gpu` in `/api/state` | `server.py:create_app.state` | `gpu_check.py:check` |
| "Does not respond", "is closed" | `Screens.tsx:StoppedScreen` | lost stream, or event `closed` | — | `events.py:EventBus.close` |

## Events from the server to the page

Sent with `events.py:EventBus.publish`, received in `live.ts:useLive`; `live.ts:refresh` decides which data loads again.

| Event | Sent by | The page |
|---|---|---|
| `hello` | `server.py:create_app.events` at each connection | loads everything again |
| `library` | engine, when recordings or imports change | loads the library and all question lists |
| `added` | `engine.py:Engine._run_import` at the end | selects the recording, or says that it is already there |
| `questions` | engine, when a question changes | loads the questions of that recording |
| `recording` | `server.py:create_app.rename_speaker` | loads that transcript and its names |
| `progress` | `engine.py:Engine._report` | status text and bar |
| `setup` | `engine.py:Engine._set_setup` | download screen |
| `closed` | `events.py:EventBus.close` | "Audio Q&A is closed" |

## The two long flows

**A new recording.** `server.py:create_app.add_import` saves the upload → `database.py:Database.add_import` (`queued`) → engine thread takes it → `ingest.py:ingest` (WAV, id = hash of the content) → the model process asks "continue?"; the engine says no if the library has that id → `asr.py:CohereASR.transcribe` → `diarize.py:NemotronDiarizer.diarize` → `align.py:align` → `chunking.py:turn_window_chunks` → `embed.py:HFEmbedder.encode_documents` → `index.py:LibraryIndex.replace_recording` → back in the engine: `database.py:Database.add_recording` stores the transcript and deletes the import in one step → upload deleted → event `added`.

**A question.** `server.py:create_app.ask` → `database.py:Database.add_question` → engine thread (before waiting recordings) → `ollama.py:OllamaRuntime.ensure_running` → `models.py:ModelHost.prepare_answers` → `pipeline.py:Pipeline.ask`: `search.py:hybrid` (20 passages) → `models.py:StreamedReranker.score` (best 5) → `lc.py:generate_structured` → `verify.py:verify` → back in the engine: `engine.py:outcome_of`, `engine.py:Engine._citation` → `database.py:Database.answer_question` → event `questions`.

## Stored data

Folder: `paths.py:Paths` (Linux `~/.local/share/audio-qa`, or `AUDIOQA_HOME`).

| File | Contents | Written by |
|---|---|---|
| `app.sqlite` | recordings with transcript and loudness, speaker names, imports, questions, scope, citations, stage costs | `database.py:Database`, only in the server process |
| `index.sqlite` | passages, keyword index, vectors, indexed texts | `index.py:LibraryIndex`: model process writes and searches, engine deletes |
| `media/wav/<id>.wav` | 16 kHz mono audio, used for models and playback | `ingest.py:decode_to_wav` |
| `uploads/` | files that wait or failed | `server.py:create_app.add_import` |
| `state/` | `server.lock`, `server.json` (address), `ollama.pid`, `*.incomplete` (unfinished downloads) | `service.py:serve`, `ollama.py:OllamaRuntime`, `downloads.py:fetch_repository` |
| `ollama/` | own copy of Ollama and its models | `downloads.py:fetch_runtime` |
| `logs/` | `server`, `models`, `downloads`, `ollama`, `start` | `logs.py:configure` |

## Change these together

Each row is one fact that stands in more than one file. Nothing warns you when only one place changes.

| Fact | Places |
|---|---|
| Accepted file types | `ALLOWED_EXTENSIONS` in `audioqa/ingest.py`; `TYPES` in `Imports.tsx` |
| Stages of a recording | `STAGES`, `PER_AUDIO_SECOND`, `INITIAL_COSTS` in `estimate.py`; `progress(...)` calls in `models.py`; `STAGES` in `Imports.tsx` |
| Stages of a question (`load`, `search`, `write`) | `models.py:ModelHost.ask`, `models.py:ModelHost.prepare_answers`; `STAGES` in `QuestionItem.tsx` |
| Refusal reasons | `verify.py:verify`, `no_evidence` in `pipeline.py:Pipeline.ask`; `engine.py:outcome_of` |
| Outcomes | `engine.py:outcome_of`; `Question` in `api.ts`; `QuestionItem.tsx:QuestionItem` |
| Shape of API data | `database.py`, `server.py`; types in `api.ts` |
| Event names | senders in `engine.py` and `server.py`; `ServerEvent` in `api.ts`; `live.ts:refresh` |
| Embedding model | `EMBEDDER` in `audioqa/app/index.py`; `models.py:QuestionEmbedder`; a change makes every stored index invalid |
| Model files to download | `MODEL_FILES` in `downloads.py`; `asr.py:resolve_model_path` |
| Context size | `CONTEXT_TOKENS` in `audioqa/app/ollama.py`; default of `lc.py:make_chat` |
| Smallest graphics card | `MIN_MEMORY_MIB` in `gpu_check.py`; `MIN_GPU_MIB` in `install.sh`; `$minGpuMiB` in `install.ps1` |
| Port 47821 | `PORT` in `service.py`; `SERVER` in `web/vite.config.ts` |
| Longest question (1000), longest name (60) | `server.py:NewQuestion`, `server.py:SpeakerName`; `MAX_LENGTH` in `AskBox.tsx` and `Speakers.tsx` |
| Model process interface | `worker.py:run_model_job`, `models.py:ModelHost`; the fake in `tests/app/fake_models.py` |

<!-- files -->
## App: start, stop and files

### `audioqa/app/__init__.py`

Holds `__version__`, the version of the application and of the release.

### `audioqa/app/__main__.py`

Makes `python -m audioqa.app` work.

### `audioqa/app/cli.py`

The command `audio-qa`. A `StartError` is printed and ends with exit code 1.

- L12 `_open` — Start the server if needed and open the browser. This is the menu entry and the default command.
- L19 `_serve` — Run the server in this process.
- L25 `_stop` — Stop the running server.
- L30 `_status` — Print version, address, graphics card and folder. Exit code 1 without a supported card.
- L40 `_shortcut` — Add the menu entry.
- L45 `_uninstall` — Stop, remove the menu entry, and with `--delete-library` delete the whole data folder.
- L61 `main` — Read the arguments and run one of the functions above.

### `audioqa/app/service.py`

One running copy: lock, port, address file, start in the background, stop.

- L29 `_address_file` — Path of `state/server.json`.
- L33 `running_url` — Address of the running copy after a health check of its instance id, or None.
- L42 `_listen` — Open port 47821, or any free port if it is taken.
- L57 `serve` — Take the lock, build engine and app, write the address file, run uvicorn until quit.
- L64 `_serve` — Lock, port, engine and server; `serve` turns file and database errors into a `StartError`.
- L103 `start_in_background` — Start `serve` as a separate process and wait up to 60 s for its address.
- L135 `stop` — Call `/api/quit` and wait until the processes end.
- L147 `_server_processes` — The server process, and on Windows also its launcher.
- L160 `ignore_hangup` — Keep the server alive when the terminal closes.

### `audioqa/app/error_page.py`

Page that explains a failed start when there is no terminal.

- L28 `show` — Serve one page with the message, open it in the browser, wait until it was loaded.

### `audioqa/app/shortcut.py`

Entry in the Linux applications menu or the Windows Start menu.

- L25 `program` — Path of `audio-qa-app`, the start program without a console window.
- L30 `_linux_entry` — Path of the `.desktop` file.
- L35 `_windows_link` — Path of the `.lnk` file.
- L39 `_copy_icon` — Copy an icon from the package to the data folder.
- L46 `_quoted` — Quote a path for PowerShell.
- L50 `install` — Write the menu entry.
- L66 `remove` — Delete the menu entry.

### `audioqa/app/paths.py`

Every file and folder of the application.

- L11 `Paths` — Folder layout below one root.
- L15 `Paths.default` — Root from `AUDIOQA_HOME` or the user data folder of the system.
- L21 `Paths.database` — `app.sqlite`.
- L25 `Paths.index` — `index.sqlite`.
- L29 `Paths.media` — Cache folder that the pipeline gets; WAV files are in `wav/` below it.
- L33 `Paths.uploads` — Uploaded files that wait or failed.
- L37 `Paths.ollama` — Own copy of Ollama and its models.
- L41 `Paths.logs` — Log files.
- L45 `Paths.state` — Lock, address, process id, download markers.
- L48 `Paths.audio` — WAV file of one recording.
- L51 `Paths.create` — Create the folders; only the user can read them on Linux.

### `audioqa/app/logs.py`

Log set-up for each process.

- L8 `configure` — Write to one file, 2 MB, two old copies.

### `audioqa/app/errors.py`

`JobError`, the general texts (`UNEXPECTED`, `DISK_FULL`, `GPU_FULL`) and the check for a full disk.

- L9 `StartError` — The application cannot start; the text is for the user.
- L13 `JobError` — A failed job with a text for the user. Any other exception becomes the general text `UNEXPECTED`.
- L22 `no_space` — Less than 1 MiB free on the disk of a folder.
- L29 `is_disk_full` — Did this error come from a full disk? SQLite often says only "disk I/O error", so the free space counts too.
- L35 `job_message` — Text for an error that nobody expected: `DISK_FULL` or `UNEXPECTED`.
- L39 `library_message` — Text for a library that cannot be opened: full disk, or what the system says.

### `audioqa/app/gpu_check.py`

Is there an NVIDIA card with about 8 GB?

- L12 `Gpu` — One card as `nvidia-smi` reports it.
- L20 `GpuStatus` — Supported or not, with the text for the user.
- L26 `GpuStatus.to_dict` — For `/api/state`.
- L30 `list_gpus` — Ask `nvidia-smi`; an empty list on any failure.
- L48 `best_gpu` — The card with the most memory.
- L52 `check` — Status of the best card.

## App: server and jobs

### `audioqa/app/server.py`

HTTP routes. They check input and call the engine or the database; no job logic is here.

- L37 `cache_rule` — Cache header: built files for ever, API never.
- L45 `LocalOnly` — Middleware that refuses other hosts and other web sites, and adds the security headers.
- L46 `LocalOnly.__init__` — Allowed host names with the port.
- L50 `LocalOnly.__call__` — Check Host, Origin and Sec-Fetch headers of each request.
- L71 `SpeakerName` — Body of a rename: up to 60 characters.
- L75 `NewQuestion` — Body of a question: 1 to 1000 characters and the recordings to search.
- L80 `create_app` — Build the FastAPI app: starts and stops the engine, defines all routes, serves the built page.
- L100 `create_app.health` **GET /api/health** — Version and instance id; used to find the running copy.
- L104 `create_app.state` **GET /api/state** — Graphics card, setup and last progress event.
- L108 `create_app.events` **GET /api/events** — Event stream. The first listener starts the early load of the question models.
- L116 `create_app.start_setup` **POST /api/setup** — Start or continue the downloads.
- L120 `create_app.cancel_setup` **DELETE /api/setup** — Pause the downloads.
- L124 `create_app.quit_application` **POST /api/quit** — End the event streams and stop the server.
- L129 `create_app.library` **GET /api/library** — All recordings and imports.
- L133 `create_app.add_import` **POST /api/imports** — Check type and size, stream the file to `uploads/`, add the job. Errors: 413, 415, 422, 507.
- L166 `create_app.retry_import` **POST /api/imports/{import_id}/retry** — Queue a failed recording again.
- L170 `create_app.remove_import` **DELETE /api/imports/{import_id}** — Cancel or remove a recording that is not finished.
- L174 `create_app.recording` **GET /api/recordings/{recording_id}** — Transcript lines, speakers with names, loudness.
- L182 `create_app.rename_speaker` **PUT /api/recordings/{recording_id}/speakers/{speaker}** — Save a name; an empty name restores the default.
- L190 `create_app.delete_recording` **DELETE /api/recordings/{recording_id}** — Delete a recording and what belongs to it.
- L195 `create_app.audio` **GET /api/recordings/{recording_id}/audio** — The WAV file; supports ranges for seeking.
- L203 `create_app.questions` **GET /api/recordings/{recording_id}/questions** — Questions and answers of one recording.
- L208 `create_app.ask` **POST /api/recordings/{recording_id}/questions** — Add a question; no scope means only this recording.
- L216 `create_app.retry_question` **POST /api/questions/{question_id}/retry** — Queue a failed question again; it keeps its place.
- L220 `create_app.remove_question` **DELETE /api/questions/{question_id}** — Cancel or delete a question.

### `audioqa/app/engine.py`

The heart of the application: one thread, one job at a time, setup → questions → recordings → early load. Refusal texts are at the top.

- L39 `outcome_of` — Refusal reason of `verify.py` → `answered`, `not_found`, `unusable` or `unsupported`.
- L49 `Engine` — Owns the job thread, the two worker processes, setup state and progress.
- L50 `Engine.__init__` — Connects the parts. Tests pass fakes for the workers, the runtime, the card and the setup check.
- L76 `Engine.start` — Queue interrupted jobs again, delete stray uploads, start the thread.
- L82 `Engine._remove_stray_uploads` — Delete uploads without an import.
- L88 `Engine.stop` — End the thread, both workers and an Ollama that the app started.
- L97 `Engine.wake` — Tell the thread to look for work.
- L101 `Engine.prepare` — Ask for an early load of the question models.
- L106 `Engine.cancel` — Stop a job if it runs now, and wait until it has ended. The caller changes the database.
- L115 `Engine.snapshot` — Setup, last progress and problem text for `/api/state`.
- L119 `Engine.ready` — Card supported and setup finished; without it only setup runs.
- L122 `Engine.start_setup` — Request the downloads.
- L129 `Engine.cancel_setup` — Pause the downloads.
- L132 `Engine._loop` — The thread: check setup, then take and run jobs. No exception ends it: see `_pause`.
- L143 `Engine._wait_for_job` — Wait for the next job and mark it as current; clears the problem text, stops the model process after 30 idle minutes.
- L157 `Engine._run` — Run one job. Any exception becomes a failed job; then `_settle`, then the job is no longer current.
- L172 `Engine._settle` — Run the saves that finished jobs still owe (`_owed`). One that fails stays first in the list.
- L177 `Engine._pause` — After an error of the thread itself: tell the page why, wait `RETRY_S`, try again.
- L185 `Engine._set_problem` — Remember and send the reason why no job can run; None when work continues.
- L190 `Engine._next` — Choose the next job. This is where the order is decided.
- L208 `Engine._is_cancelled` — Function that tells a worker call whether to stop.
- L211 `Engine._fail` — Note that a job failed; `_settle` saves it. Does nothing for a cancelled job.
- L215 `Engine._save_failure` — Write the error of a job to the database and tell the page.
- L225 `Engine._report` — Remember and send a progress event.
- L229 `Engine._set_setup` — Change the setup state and send it.
- L233 `Engine._check_setup` — Find what is missing; sets `needed` or `ready`.
- L242 `Engine._run_setup` — Check disk space, download each missing item, check again.
- L262 `Engine._item_progress` — Bytes done of one download.
- L265 `Engine.add_import` — Save a new recording job; stops an early load, because the speech models need the card.
- L275 `Engine._run_import` — Transcribe one file in the model process, answer its "continue?" question, save the result. Always owes a `_discard`, which does nothing when the recording was saved.
- L312 `Engine._remove_strays` — Delete audio files and index entries that no recording of the library uses. Runs at start and after each import.
- L319 `Engine._remove_files` — Remove a recording from the index and delete its WAV.
- L326 `Engine._with_index` — Open the search index for one action. A damaged index is deleted and made again.
- L340 `Engine._unindexed` — Recordings without passages, or with passages that are too long.
- L343 `Engine._find_unindexed` — At start: note which recordings need a new index.
- L346 `Engine._run_index` — Index one recording again when nothing else waits.
- L352 `Engine._index_again` — Index recordings from their saved transcripts. Also runs before a question that needs it.
- L364 `Engine.remove_import` — Cancel, delete the entry and the upload.
- L373 `Engine.retry_import` — `failed` → `queued`.
- L380 `Engine.delete_recording` — Cancel a running question about it, then delete database rows, index entries and audio.
- L390 `Engine._run_prepare` — Load the question models early; a failure is only logged.
- L397 `Engine.add_question` — Save a question and wake the thread.
- L403 `Engine.retry_question` — `failed` → `queued`, without a new entry.
- L410 `Engine.remove_question` — Cancel and delete a question.
- L418 `Engine._run_question` — Index if needed, start Ollama, ask the model process, stop after 120 s, turn the result into an outcome, save it.
- L459 `Engine._citation` — Add the quoted lines and the playback time to a citation.

### `audioqa/app/process.py`

Start, talk to and stop a worker process. Texts `CRASHED` and `KILLED`.

- L18 `WorkerProcess` — One process that stays alive between jobs.
- L19 `WorkerProcess.__init__` — Function to run, data folder, optional graphics card.
- L25 `WorkerProcess.running` — Is the process alive?
- L28 `WorkerProcess._start` — Start it with a new pipe (method `spawn`).
- L35 `WorkerProcess.run` — Send one job and yield its messages until `done`. Ends early on cancel; raises `JobError` on failure or death.
- L60 `WorkerProcess._reason_of_death` — Killed by the system (memory), full disk, or crashed.
- L69 `WorkerProcess.reply` — Send an answer to a question of the worker.
- L72 `WorkerProcess.stop` — Stop the process and everything it started.

### `audioqa/app/worker.py`

Code that runs inside the two worker processes. Privacy variables are set here.

- L22 `_start` — Environment, log file, and a thread that ends the worker when the server ends.
- L37 `models_main` — Entry of the model process: offline mode, card, CPU threads, ffmpeg, then wait for jobs.
- L57 `run_model_job` — Job types `prepare`, `ask`, `transcribe` → the matching `ModelHost` method.
- L87 `download_main` — Entry of the download process: `runtime`, `answers`, or a model repository.
- L108 `serve` — Job loop. `JobError` and `IngestError` keep their text; other errors become `UNEXPECTED` and restart the process, or `DISK_FULL`.

### `audioqa/app/events.py`

Messages from any thread to the browser connections.

- L8 `EventBus` — One queue for each open page.
- L9 `EventBus.__init__` — Empty list of listeners.
- L14 `EventBus.listeners` — Number of open pages.
- L18 `EventBus.publish` — Send an event to all pages; safe from any thread.
- L27 `EventBus.close` — Tell all pages that the app closes.
- L30 `EventBus.stream` — Events for one page until `closed`.

### `audioqa/app/estimate.py`

Time that remains for a recording, learned from earlier ones.

- L11 `Estimator` — Expected time of each stage; costs are saved in `stage_costs`.
- L12 `Estimator.__init__` — Start values, replaced by learned costs.
- L21 `Estimator.update` — New stage or fraction.
- L29 `Estimator._expected` — Seconds for one stage, for some stages multiplied by the length of the audio.
- L32 `Estimator.remaining_s` — Seconds left; None before the length is known.
- L43 `Estimator.overall_fraction` — Position of the progress bar, 0 to 1.
- L52 `Estimator.learned_costs` — Costs after this recording, moved 40 % towards the measured time.

## App: storage

### `audioqa/app/database.py`

`app.sqlite`. Every call opens its own connection, so any thread may use it. Tables are in `MIGRATIONS`.

- L47 `Database` — All reads and writes of the application data.
- L48 `Database.__init__` — Create or upgrade the tables; refuses a library of a newer version.
- L59 `Database._connect` — Connection in one transaction, 30 s wait for a lock.
- L69 `Database.add_recording` — Save transcript, loudness and stage costs, and delete the import, in one step.
- L79 `Database.recordings` — List for the picker, newest first.
- L84 `Database.recording` — One recording with loudness, without transcript.
- L90 `Database.transcript` — The transcript of one recording.
- L95 `Database.delete_recording` — Also deletes answers that cite it and open questions that include it.
- L102 `Database.speaker_names` — Speaker id → name.
- L107 `Database.set_speaker_name` — Save a name, or delete it when empty.
- L114 `Database.add_import` — New job with status `queued`.
- L118 `Database.imports` — Jobs for the page: `queued`, `running` or `failed`.
- L123 `Database.import_paths` — Upload paths that are still needed.
- L127 `Database.import_` — One job with its path.
- L132 `Database.set_import` — Change status and error.
- L136 `Database.delete_import` — Delete the job.
- L140 `Database.next_import` — Oldest queued recording.
- L145 `Database.add_question` — Save question and scope.
- L154 `Database._question` — Add scope and citations to a row.
- L164 `Database.questions` — All questions of one recording, oldest first.
- L169 `Database.question` — One question.
- L174 `Database.next_question` — Oldest queued question.
- L179 `Database.set_question` — Change status and error.
- L183 `Database.answer_question` — Save outcome, answer, times and citations; nothing if the question was deleted.
- L192 `Database.delete_question` — Delete the question with scope and citations.
- L196 `Database.requeue_interrupted` — `running` → `queued` at start.
- L201 `Database.stage_costs` — Learned stage costs.

### `audioqa/app/index.py`

`index.sqlite`: the pipeline's `Store` with replace and delete. `EMBEDDER` is the embedding model.

- L13 `LibraryIndex` — Keeps a copy of each indexed text, because the keyword index needs it to delete an entry.
- L14 `LibraryIndex.__init__` — Open the file and add the extra table.
- L21 `LibraryIndex.recording_ids` — All recordings in the index.
- L24 `LibraryIndex.is_current` — Has passages, and none is longer than 500 words.
- L29 `LibraryIndex._remove` — Delete one recording from all index tables.
- L39 `LibraryIndex.remove_recording` — The same in its own transaction.
- L43 `LibraryIndex.replace_recording` — Delete and write one recording in one transaction.

## App: models and downloads

### `audioqa/app/models.py`

Everything that uses the graphics card, in the model process. Speech models and answer model take turns.

- L37 `is_out_of_memory` — Is this error a full graphics card?
- L41 `loudness_peaks` — 1000 loudness values for the waveform.
- L49 `StreamedReranker` — Pipeline reranker with weights in main memory; each layer goes to the card when it runs.
- L52 `StreamedReranker.__init__` — Load in half precision and set up the streaming.
- L64 `StreamedReranker.score` — Score passages; smaller batches when the card is full. Reports the stage `write` at the end.
- L81 `QuestionEmbedder` — Pipeline embedder on the processor, for questions only.
- L82 `QuestionEmbedder.__init__` — Load in half precision.
- L91 `QuestionEmbedder.encode_queries` — Reports the stage `search`, then embeds.
- L96 `PromptSizeCheck` — LangChain callback that stops a prompt that is too long before it goes to Ollama.
- L99 `PromptSizeCheck.__init__` — Tokenizer of the reranker, limit in tokens, text for the user.
- L102 `PromptSizeCheck.on_chat_model_start` — Count the tokens of all messages; raises `JobError` above the limit.
- L109 `ModelHost` — Holds the models of this process between jobs.
- L110 `ModelHost.__init__` — Settings, transcriber and index; loads no model.
- L118 `ModelHost.transcribe` — Read, transcribe, find speakers, index. One speech model at a time; half the batch size after a full card during transcription only.
- L163 `ModelHost.index_transcript` — Free the card and index a saved transcript again.
- L168 `ModelHost._add_to_index` — Cut the transcript into passages (`turn500_o2`), embed on the card, write the index.
- L188 `ModelHost.prepare_answers` — Load answer model, embedder and reranker if they are not loaded.
- L209 `ModelHost.ask` — Prepare, then run the pipeline for one question, with a `PromptSizeCheck` on the chat model. Gets recording names, not speaker names.

### `audioqa/app/ollama.py`

The Ollama server and the answer model (`ANSWER_MODEL`, `CONTEXT_TOKENS`, `VERSION`).

- L28 `Download` — Address, checksum and size of one Ollama package.
- L43 `download_for_this_computer` — Package for this system, or None.
- L47 `request` — One JSON call without a proxy.
- L54 `responds` — Does an Ollama answer at this address?
- L61 `has_model` — Is the answer model installed there?
- L68 `load_model` — Load the answer model with the right context size.
- L78 `unload_models` — Remove all models from the card before the speech models load.
- L90 `OllamaRuntime` — Find, start and stop Ollama.
- L91 `OllamaRuntime.__init__` — Folders and process id file.
- L96 `OllamaRuntime.managed_program` — Path of the downloaded copy.
- L100 `OllamaRuntime.program` — Downloaded copy, else `ollama` of the user.
- L105 `OllamaRuntime.installed` — Is any Ollama available?
- L108 `OllamaRuntime.find` — A server that runs: first one that has the answer model.
- L112 `OllamaRuntime.ensure_running` — Address of a running server; starts one on 47822 if there is none.
- L138 `OllamaRuntime.stop` — Stop only a server that the app started.
- L148 `stop_process_tree` — End a process and its children, first politely, then by force.

### `audioqa/app/downloads.py`

What setup must download, and how.

- L39 `_stopped` — Error for an interrupted download: full disk or network.
- L44 `Item` — One line of the download screen.
- L50 `items` — The six downloads with their sizes.
- L62 `repositories` — Item id → Hugging Face model.
- L67 `_marker` — File that marks an unfinished model download.
- L71 `_snapshot_complete` — All needed small files and all weight files are there.
- L80 `repository_ready` — Can this model load without a network?
- L96 `missing` — Items that are not ready. Starts Ollama to look for the answer model.
- L108 `check_space` — Enough disk for the downloads and 3 GB more?
- L120 `fetch_repository` — Download one model; continues after an interruption.
- L150 `_folder_size` — Bytes in a folder, for the progress.
- L160 `fetch_runtime` — Download, check and unpack Ollama.
- L176 `_download` — One file with resume and checksum.
- L207 `_unpack` — `.zip` or `.tar.zst`.
- L220 `fetch_answer_model` — Let Ollama download the answer model; an end without `success` is an error.

## App: evidence

### `audioqa/app/locate.py`

Which lines of a cited passage support the answer.

- L15 `_words` — Words of three or more characters, without common words.
- L19 `supporting_lines` — Up to three lines that share the rarest words with question and answer, plus up to two to finish the sentence.

## Web page: state and data

### `audioqa/app/web/src/main.tsx`

Starts React. Data never goes stale by time; events make it load again.

- L11 `client` — Store for server data (React Query).

### `audioqa/app/web/src/App.tsx`

Decides which screen shows, and joins header, conversation and transcript.

- L14 `App` — Start, setup, unsupported, closed or main screen; holds the open transcript and the notice.
- L97 `DropArea` — Drop files anywhere on the page.

### `audioqa/app/web/src/api.ts`

All calls to the server and the types of its data. The types must match `server.py` and `database.py`.

- L1 `Recording` — Recording in the picker.
- L8 `Import` — Recording that is not finished.
- L15 `Library` — Recordings and imports.
- L20 `Segment` — One transcript line.
- L27 `Speaker` — Id and optional name.
- L32 `RecordingDetail` — Recording with loudness, speakers and lines.
- L38 `Citation` — Source of an answer: playback time, passage, quoted lines.
- L46 `Question` — Question with status, outcome, answer and citations.
- L58 `SetupItem` — One download.
- L65 `Setup` — State of the setup.
- L71 `Progress` — Progress of a recording or a question.
- L75 `AppState` — Answer of `/api/state`.
- L84 `ServerEvent` — All event types.
- L92 `ApiError` — Error with a text for the user.
- L94 `OFFLINE` — Text when the server does not answer.
- L96 `call` — One request; turns failures into `ApiError`.
- L108 `detailOf` — The error text in a reply of the server, or null.
- L117 `errorMessage` — Text from the server, or a general text.
- L121 `json` — Options for a request with a JSON body.
- L127 `api` — One function for each route.
- L128 `api.state` **GET /api/state** — Setup, card and progress.
- L129 `api.startSetup` **POST /api/setup** — Start the downloads.
- L130 `api.cancelSetup` **DELETE /api/setup** — Pause the downloads.
- L131 `api.quit` **POST /api/quit** — Stop the application.
- L132 `api.library` **GET /api/library** — Recordings and imports.
- L133 `api.recording` **GET /api/recordings/{id}** — Transcript, names and loudness.
- L134 `api.deleteRecording` **DELETE /api/recordings/{id}** — Delete a recording.
- L135 `api.renameSpeaker` **PUT /api/recordings/{id}/speakers/{speaker}** — Name a speaker.
- L137 `api.retryImport` **POST /api/imports/{id}/retry** — Try a failed recording again.
- L138 `api.removeImport` **DELETE /api/imports/{id}** — Cancel or remove a recording in progress.
- L139 `api.questions` **GET /api/recordings/{id}/questions** — Questions of a recording.
- L140 `api.ask` **POST /api/recordings/{id}/questions** — Ask a question.
- L142 `api.removeQuestion` **DELETE /api/questions/{id}** — Cancel or delete a question.
- L145 `upload` — Send one file with progress (XMLHttpRequest).

### `audioqa/app/web/src/live.ts`

The event stream.

- L5 `LiveProgress` — Progress with the time when it arrived.
- L6 `Connection` — `connecting`, `open`, `lost` or `closed`.
- L7 `Added` — Event for a finished recording.
- L9 `refresh` — Event → which data loads again.
- L32 `useLive` — Open the stream; returns connection and last progress.

### `audioqa/app/web/src/uploads.ts`

Files on their way to the server.

- L5 `useUploads` — Sends files one after the other and keeps their progress.

### `audioqa/app/web/src/selection.ts`

The chosen recording is in the address (`#/recording/<id>`).

- L3 `read` — Id from the address.
- L5 `subscribe` — Listen to address changes.
- L10 `pinSelection` — Put the shown recording into the address without a history entry.
- L16 `useSelection` — Current id and a function to change it.

### `audioqa/app/web/src/player.ts`

One audio element for the whole page.

- L3 `PlayerState` — Recording, time, speed, playing, error.
- L11 `Player` — Plays one recording at a time.
- L16 `Player.constructor` — Connect the audio events to the state.
- L23 `Player.set` — Change the state and tell the components.
- L28 `Player.open` — Load another recording if needed.
- L36 `Player.playFrom` — Play from a time; used by sources and transcript lines.
- L43 `Player.seek` — Move without starting.
- L49 `Player.toggle` — Play or pause.
- L55 `Player.resume` — Start playing.
- L59 `Player.pause` — Pause.
- L63 `Player.close` — Forget a recording that is deleted.
- L71 `Player.setRate` — Playback speed.
- L77 `Player.subscribe` — For `usePlayer`.
- L82 `Player.snapshot` — For `usePlayer`.
- L85 `player` — The one player.
- L87 `usePlayer` — Player state in a component.

### `audioqa/app/web/src/format.ts`

Pure functions for texts and lists. Tested in `format.test.ts`.

- L3 `clock` — Seconds → `1:02:03`.
- L11 `timeLeft` — Seconds → "3 min left".
- L17 `bytes` — Bytes → GB or MB.
- L21 `speakerName` — Given name, or "Speaker 1".
- L26 `speakerColor` — Colour number 0 to 3.
- L35 `Turn` — Paragraph of one speaker.
- L43 `turns` — Lines → paragraphs; a new one after 45 s of one speaker.
- L53 `indexAt` — Last item that starts at or before a time.
- L64 `bars` — Fewer loudness values, keeping the loudest.
- L73 `scopeLabel` — Text for the searched recordings.

## Web page: components

### `audioqa/app/web/src/components/Header.tsx`

Top bar: picker, add, recordings in progress, transcript button, menu with delete and quit.

- L26 `Header` — The bar and its two confirmations.
- L32 `Header.remove` — Hide the recording at once, delete it, and load the list again after an error.
- L128 `Status` — Short text about the recording in progress.
- L132 `ImportStatusText` — The same for one import.

### `audioqa/app/web/src/components/Imports.tsx`

Adding recordings and their progress. `STAGES` has the texts, `TYPES` the file types.

- L7 `Upload` — A file that is being copied.
- L24 `AddButton` — Button with the hidden file input.
- L47 `useCountdown` — Counts the time left down between two events.
- L59 `useImportStatus` — Text and fraction for one import.
- L68 `Bar` — Progress bar.
- L83 `ImportRow` — One recording with try again and cancel.
- L109 `ImportListProps` — Input of the list.
- L116 `ImportList` — Imports, then uploads.
- L135 `Welcome` — Screen of an empty library.

### `audioqa/app/web/src/components/Conversation.tsx`

Questions of one recording and the question box.

- L20 `useStickToEnd` — Keeps the newest answer in view unless the user scrolls up.
- L52 `Conversation` — List of questions; retry deletes the old question and asks again.
- L59 `Conversation.ask` — Send a question for this recording.

### `audioqa/app/web/src/components/AskBox.tsx`

Question box with the choice of recordings.

- L17 `AskBox` — Text, scope and send button; Enter sends.
- L25 `AskBox.submit` — Send, and clear the text on success.
- L40 `AskBox.toggle` — Add or remove a recording; at least one stays.

### `audioqa/app/web/src/components/QuestionItem.tsx`

One question with its state. `STAGES` has the texts.

- L23 `QuestionItem` — Working, failed with retry, answered with sources, or refusal.

### `audioqa/app/web/src/components/Evidence.tsx`

One source of an answer.

- L9 `Evidence` — Play button, quoted lines with speaker, waveform, link to the transcript.

### `audioqa/app/web/src/components/TranscriptPanel.tsx`

Transcript beside the conversation.

- L11 `TranscriptView` — Which recording, and optionally the time, passage and quote to show.
- L27 `TranscriptPanel` — Loads the recording; speakers, lines and player.
- L49 `Lines` — Only visible paragraphs are in the page; marks the quote and the line that plays, and follows playback.
- L125 `PlayerBar` — Play, back 10 s, waveform and speed.

### `audioqa/app/web/src/components/Speakers.tsx`

Speaker names above the transcript.

- L8 `Speakers` — One button for each speaker.
- L42 `NameInput` — Text field; Enter or leaving saves, Escape cancels.

### `audioqa/app/web/src/components/Waveform.tsx`

Loudness bars as a slider.

- L14 `Waveform` — Draws 200 bars and the position.
- L18 `Waveform.onClick` — Click → time.
- L23 `Waveform.onKeyDown` — Arrow keys move 5 s.

### `audioqa/app/web/src/components/Screens.tsx`

Full-page screens.

- L4 `UnsupportedScreen` — No suitable graphics card.
- L13 `ProblemScreen` — Shown instead of the library when it cannot be read at the first load.
- L24 `StoppedScreen` — Closed on purpose, or no answer from the server.
- L37 `SetupScreen` — Downloads with progress, pause and errors.

### `audioqa/app/web/src/components/Popover.tsx`

Button with a panel.

- L11 `Popover` — Closes with Escape, a click outside or a menu choice.
- L16 `Popover.place` — Position above or below the button.

### `audioqa/app/web/src/components/Confirm.tsx`

Question before delete and quit.

- L11 `Confirm` — Dialog with cancel and one action.

### `audioqa/app/web/src/components/Notice.tsx`

Short message at the bottom.

- L6 `Notice` — Closes by itself after 8 s.

## Pipeline: from file to transcript

### `audioqa/__init__.py`

Public names of the speech pipeline.

### `audioqa/config.py`

Settings with environment overrides (`AUDIOQA_...`): limits, model names, batch size, offline mode.

- L12 `_env_int` — Whole number from the environment, or the default.
- L19 `_env_float` — Number from the environment, or the default.
- L27 `Settings` — Limits: 2 GB, 4 hours. Speech batch 8.
- L53 `Settings.max_upload_bytes` — Upload limit in bytes.

### `audioqa/ingest.py`

Check a file and decode it with ffmpeg to 16 kHz mono WAV.

- L43 `IngestError` — Problem with a file, with a text for the user.
- L48 `Recording` — Id, name, WAV path, length, size.
- L58 `Probe` — Audio tracks and length from the file header.
- L64 `safe_filename` — Base name with only ASCII letters, digits and `._ -`; everything else becomes `_`.
- L82 `is_recording_id` — 16 hexadecimal characters?
- L86 `check_extension` — Refuse other file types.
- L93 `content_hash` — Recording id: start of the SHA-256 of the content. The same file always gets the same id.
- L102 `find_ffmpeg` — `AUDIOQA_FFMPEG`, else ffmpeg on the PATH.
- L109 `wav_duration` — Length from the WAV header.
- L114 `_run_ffmpeg` — Run ffmpeg and return exit code and messages.
- L119 `probe` — Read `Probe` from the messages of ffmpeg.
- L128 `ends_early` — Is the last part of an Ogg, WAV, AVI or WMA file missing?
- L157 `_clock` — Seconds as `m:ss`.
- L162 `_missing_part` — Warning for the user when a part could not be read.
- L176 `_mix` — ffmpeg options that add all audio tracks.
- L183 `decode_to_wav` — Run ffmpeg into a `.part` file, then rename. Fails on the exit code; messages of ffmpeg with exit code 0 are ignored.
- L233 `_store_warning` — Write the warning into the WAV file.
- L246 `wav_warning` — Read the warning from the WAV file.
- L257 `ingest` — All checks, then the WAV from the cache or from ffmpeg.
- L285 `read_wav` — WAV → samples from -1 to 1.

### `audioqa/transcriber.py`

The speech stages in order: ingest, asr, diarize, align.

- L30 `Transcriber` — Speech model and speaker model behind one call.
- L31 `Transcriber.__init__` — Default models, or the ones that are passed in.
- L39 `Transcriber.load` — Load both models. The app does not use it, because both do not fit with the rest.
- L54 `Transcriber.unload` — Free both models.
- L58 `Transcriber.transcribe` — File → `Transcript`, with progress and times for each stage.

### `audioqa/asr.py`

Speech to text with Cohere Transcribe 2.0.

- L22 `resolve_model_path` — Local folder of a Hugging Face model.
- L31 `merge_unaligned` — Put words without a time between their neighbours.
- L72 `CohereASR` — The speech model.
- L75 `CohereASR.__init__` — Settings only; loads nothing.
- L81 `CohereASR.load` — Load to the card.
- L94 `CohereASR.unload` — Free the card.
- L99 `CohereASR.transcribe` — Samples → words with times, in batches of 35 s parts. English only.

### `audioqa/diarize.py`

Who speaks when, with NVIDIA Nemotron-3-Diarization.

- L19 `build_diarizer` — Model that the setting names.
- L31 `NemotronDiarizer` — The speaker model.
- L34 `NemotronDiarizer.__init__` — Settings only; loads nothing.
- L40 `NemotronDiarizer.load` — Load to the card.
- L51 `NemotronDiarizer.unload` — Free the card.
- L56 `NemotronDiarizer.logits` — Speaker scores for each 10 ms; the whole recording in one call.
- L66 `NemotronDiarizer.turns_from_logits` — Scores above the threshold → speaker turns, which may overlap.
- L74 `NemotronDiarizer.diarize` — Samples → turns.

### `audioqa/align.py`

Join words and speaker turns.

- L20 `Turn` — Speaker, start, end.
- L26 `assign_speakers` — Speaker with the longest overlap, else the nearest turn within 1 s, else the speaker before.
- L72 `repair_sentences` — Give stray words of a sentence to its main speaker.
- L100 `relabel_speakers` — `SPEAKER_00`, `SPEAKER_01`, … in order of first word.
- L111 `align` — Words and turns → transcript lines.

### `audioqa/transcript.py`

Data classes of the transcript and its text formats.

- L13 `Word` — Text, times, speaker.
- L21 `Segment` — One line: speaker, times, text, words.
- L31 `Transcript` — Recording with all lines; this is what the database stores.
- L42 `Transcript.words` — All words.
- L46 `Transcript.speakers` — Speakers in order of appearance.
- L53 `Transcript.to_dict` — For JSON and the worker pipe.
- L56 `Transcript.to_json` — JSON text.
- L60 `Transcript.from_dict` — Back from a dictionary.
- L75 `Transcript.from_json` — Back from JSON.
- L78 `Transcript.to_txt` — Plain text; not used by the app yet.
- L81 `Transcript.to_srt` — Subtitles; not used by the app yet.
- L85 `join_words` — Words → text.
- L90 `build_segments` — New line at a speaker change, a pause over 1.2 s, a sentence end after 12 words, or 60 words.
- L133 `_ts` — Time for SRT and TXT.
- L141 `_name` — Speaker name or id.
- L145 `to_srt` — Subtitles with optional names.
- L153 `to_txt` — Plain text with optional names.

### `audioqa/gpu.py`

Graphics memory helpers.

- L10 `_Memory` — Structure for the NVIDIA library.
- L14 `VramMonitor` — Highest memory use during a block; for measurements.
- L22 `VramMonitor.__init__` — Connect to the NVIDIA library.
- L36 `VramMonitor.read_mib` — Memory in use now.
- L44 `VramMonitor._loop` — Sample in a thread.
- L50 `VramMonitor.__enter__` — Start.
- L57 `VramMonitor.__exit__` — Stop and keep the peak.
- L68 `sync_cuda` — Wait for the card, for correct times.
- L78 `free_gpu` — Give unused memory back.

### `audioqa/baselines.py`

Whisper and pyannote, for comparison only. The app does not use them.

- L19 `WhisperASR` — Same interface as `CohereASR`.
- L22 `WhisperASR.__init__` — Settings only.
- L26 `WhisperASR.load` — Load to the card.
- L34 `WhisperASR.unload` — Free the card.
- L38 `WhisperASR.transcribe` — Samples → words.
- L54 `PyannoteDiarizer` — Same interface as `NemotronDiarizer`.
- L57 `PyannoteDiarizer.__init__` — Settings only.
- L61 `PyannoteDiarizer.load` — Load to the card.
- L70 `PyannoteDiarizer.unload` — Free the card.
- L74 `PyannoteDiarizer.diarize` — Samples → turns.

## Pipeline: search

### `audioqa/retrieval/__init__.py`

Public names of the search code.

### `audioqa/retrieval/chunking.py`

Transcript → passages. `CHUNKERS` names the variants; the app uses `turn500_o2`.

- L18 `Chunk` — Passage with times, text and turns.
- L27 `Chunk.id` — `<recording id>#<number>`.
- L31 `Chunk.n_words` — Number of words.
- L35 `Chunk.speakers` — Speakers in the passage.
- L43 `_seg_get` — Read a field of a dictionary or an object.
- L47 `_norm_segments` — Clean, sorted lines.
- L64 `_turn_of` — Line → turn.
- L68 `segment_chunks` — One passage for each line.
- L73 `_speaker_groups` — Consecutive segments of one speaker.
- L87 `_join` — Segments as one turn.
- L91 `merge_turns` — Join lines of the same speaker into one turn, without a size limit.
- L96 `_cut_segment` — Cut one segment that is too long.
- L107 `split_long_turns` — Speaker turns; a turn longer than a passage becomes several parts.
- L134 `turn_window_chunks` — Whole turns up to a word limit, with overlap. A single longer turn stays one passage.
- L159 `_flat_words` — All words with time and speaker.
- L176 `fixed_window_chunks` — Windows with a fixed number of words.
- L200 `with_header` — Passage with recording name, time and speaker ids. Only the index gets this text, not the answer model.

### `audioqa/retrieval/store.py`

SQLite file with passages, keyword index (FTS5) and vectors (sqlite-vec). One thread only.

- L22 `Hit` — Passage that a search found.
- L34 `fts_query` — Question → safe keyword query; None when only common words remain.
- L41 `Store` — The index file.
- L42 `Store.__init__` — Open it and load the vector extension.
- L52 `Store._init` — Create the tables.
- L67 `Store.close` — Close the file.
- L71 `Store.add_recording` — Row for a recording.
- L74 `Store.add_chunks` — Passages, keyword text and vectors; commits by itself.
- L92 `Store.count` — Number of passages.
- L97 `Store._hits` — Row numbers → `Hit`.
- L104 `Store.bm25_search` — Keyword search, optionally in some recordings.
- L118 `Store.dense_search` — Vector search, one query for each recording.
- L132 `Store.disk_bytes` — Size of the file.

### `audioqa/retrieval/search.py`

Search methods. The app uses `hybrid`.

- L15 `rrf` — Join ranked lists by rank.
- L36 `bm25` — Keyword search only.
- L40 `dense` — Vector search only.
- L44 `hybrid` — 50 from each search, joined with `rrf`.
- L53 `search_global` — One index for all recordings; for evaluation.
- L58 `search_per_recording` — One index for each recording; for evaluation.

### `audioqa/retrieval/embed.py`

Text → vector.

- L15 `EmbedderSpec` — Model name, question template, size.
- L28 `HFEmbedder` — Embedding model from Hugging Face.
- L31 `HFEmbedder.__init__` — Load to a device; `max_length` cuts longer texts.
- L40 `HFEmbedder.unload` — Free the memory.
- L50 `HFEmbedder._encode` — Batches, longest first; vector of the last token.
- L65 `HFEmbedder.encode_documents` — Vectors of passages.
- L68 `HFEmbedder.encode_queries` — Vectors of questions, with the template.
- L71 `HFEmbedder.time_queries` — Time for each question; for evaluation.
- L81 `FakeEmbedder` — Vectors from word hashes, for tests.
- L84 `FakeEmbedder.__init__` — Size of the vectors.
- L88 `FakeEmbedder._vec` — Vector of one text.
- L98 `FakeEmbedder.encode_documents` — Vectors of passages.
- L101 `FakeEmbedder.encode_queries` — Vectors of questions.

### `audioqa/retrieval/rerank.py`

Second, more exact ranking with Qwen3-Reranker.

- L13 `QwenReranker` — Yes/no model for a question and a passage.
- L14 `QwenReranker.__init__` — Load to a device. The app has its own version: `StreamedReranker`.
- L25 `QwenReranker.score` — Share of "yes" for each passage; longer texts are cut.
- L38 `QwenReranker.rerank` — Passages in the new order.
- L49 `rerank_with` — The same for any object with `score`; the app uses this one.

## Pipeline: from question to answer

### `audioqa/pipeline.py`

One question from search to checked answer.

- L20 `Answer` — Text, citations, refusal reason and times.
- L34 `Pipeline` — Search index, embedder, chat model and reranker together.
- L35 `Pipeline.__init__` — Best 5 of 20 passages. `names` are recording names.
- L42 `Pipeline.retrieve` — Search and rank.
- L48 `Pipeline._chain` — The LangChain steps; no parallel steps, because the index allows one thread.
- L62 `Pipeline.ask` — Question → `Answer`. Without passages it refuses with `no_evidence` and does not call the model.

### `audioqa/lc.py`

LangChain parts that `pipeline.py` joins.

- L31 `AnswerModel` — Form of the model's reply.
- L39 `_literal` — Protect braces in the prompt.
- L49 `prompt_vars` — Passages and question for the prompt. A passage has recording name, time and text, without speakers.
- L56 `parse_with_langchain` — Reply → dictionary; for the comparison tests.
- L63 `verified_tuple` — Checked result; for the comparison tests.
- L69 `make_chat` — Chat model at an Ollama address: no thinking, temperature 0, up to 512 tokens.
- L76 `_FirstToken` — Measures the time to the first token.
- L77 `_FirstToken.__init__` — No time yet.
- L80 `_FirstToken.on_llm_new_token` — Save the time of the first token.
- L85 `_result` — Reply text, times and token counts.
- L91 `generate_client` — Older call without a template; for the comparison tests.
- L101 `structured_chain` — Prompt and model with a fixed reply form.
- L105 `generate_structured` — The call that the app uses. An unusable reply gives None.
- L113 `to_doc` — `Hit` → LangChain document.
- L119 `TranscriptRetriever` — The hybrid search as a LangChain retriever.
- L129 `TranscriptRetriever._get_relevant_documents` — Embed the question and search.
- L139 `HitReranker` — The reranker as a LangChain step.
- L147 `HitReranker.compress_documents` — Rank and keep the best.
- L154 `TopK` — Used without a reranker.
- L160 `TopK.compress_documents` — Keep the first ones.
- L167 `retriever` — Search and ranking together.

### `audioqa/answer.py`

`SYSTEM_PROMPT` (used by the app) and the older Ollama client (evaluation and tests only).

- L37 `fmt_time` — Seconds → clock time.
- L42 `build_user_prompt` — Older form of the prompt; must equal `lc.py`.
- L54 `LLMResult` — Reply text, times and token counts.
- L62 `parse_json_output` — Find the JSON object in a reply.
- L85 `OllamaLLM` — Older client; evaluation only.
- L97 `OllamaLLM.generate` — One streamed call.
- L125 `OllamaLLM.unload` — Remove the model from the card.
- L150 `_evidence_answer` — Test variant: exact quotes must be in the passages.
- L181 `_turn_context` — Test variant: numbered turns with speakers.
- L196 `generate_answer` — One call with a chosen variant; evaluation only.

### `audioqa/context.py`

Experiment of the pipeline chat: speaker-labelled context. The question path does not use it yet.

- L20 `Block` — About 100 words with speakers and times.
- L28 `_words` — Lower-case words of a text.
- L32 `_merge` — Join turns of one speaker.
- L43 `_return_sentence_ends` — Give the last words of a sentence back to its speaker.
- L63 `readable_turns` — Clean turns for the prompt.
- L85 `_sentences` — Cut a long turn at sentence ends.
- L104 `speaker_name` — Name of a speaker, or `Speaker 1`.
- L111 `make_blocks` — Transcript as numbered blocks.
- L127 `estimate_tokens` — Tokens from the number of characters.
- L131 `unique_turns` — Turns of several passages without repeats.
- L140 `blocks_from_hits` — Blocks from the passages of the search.
- L157 `fit_passages` — Keep what fits in the token budget.
- L174 `fmt_time` — Time as text.
- L179 `render` — Blocks as the text of the prompt.

### `audioqa/verify.py`

Check the citations and decide whether to refuse.

- L17 `Citation` — Checked source with passage, times and turns.
- L29 `Verified` — Answer or refusal, with the reason.
- L37 `parse_citation` — Accepts `3`, `"3"`, `"[3]"`, `"S3"` or a passage id.
- L59 `verify` — Refuses with `invalid_output`, `model_flag`, `no_valid_citation`, `empty_answer` or `score_floor`. It checks that a source exists, not that it supports the answer.

## Install and release

### `install.sh`

Linux installer and updater.

- L12 `say` — Print a line.
- L13 `fail` — Print an error and stop.
- L15 `check_computer` — System, processor, graphics card and disk space, before anything is installed.
- L36 `find_uv` — Use uv, or install it.
- L47 `download` — One file of the release.
- L51 `main` — Check, download, compare checksums, stop the old copy, install, add the menu entry, open.

### `install.ps1`

Windows installer and updater, same steps.

- L14 `Test-Computer` — Processor, graphics card and disk space.
- L29 `Test-Uv` — Is a suitable uv installed?
- L34 `Get-ReleaseFile` — One file of the release.
- L39 `Invoke-Checked` — Run a program and stop on an error code.

### `scripts/build_release.sh`

Build page, wheel, package versions and checksums into `dist/`.

### `scripts/code_map.py`

Keeps this map in step with the code.

- L22 `git` — Output of a git command.
- L26 `files` — Files that git knows or that are new.
- L30 `python_symbols` — Functions, classes and routes of a Python file.
- L58 `text_symbols` — Functions of TypeScript, shell and PowerShell files.
- L84 `symbols` — Either of the two.
- L90 `refresh` — Rebuild the file part of this map and find problems.
- L139 `to_review` — Functions that changed after the last commit of this map.
- L151 `generated` — Text of the map of tests and evaluation scripts.
- L175 `main` — Command line.
