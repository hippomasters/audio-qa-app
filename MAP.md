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
| Colours, spacing, dark mode | `audioqa/app/web/src/styles/`: `base.css` (colours, buttons), `room.css`, `answers.css`, `pages.css` |
| Which words of an answer are marked | `proof.ts:explain`, `proof.ts:bestSource` |
| The line from a phrase to a quote | `ProofLine.tsx:route` |
| The word that is spoken now | `Line.tsx:Line`, `spoken.ts:lineAt`, `player.ts:Player.follow` |
| Suggested questions | `engine.py:Engine._run_suggest`, `engine.py:Engine._run_check`, `SUGGEST_PROMPT` in `models.py` |
| Tray icon, start with the computer | `tray.py:start`, `autostart.py:enable` |
| A failed start without a terminal | `error_page.py:show`, `errors.py:library_message` |

## From the screen to the code

| On the screen | Component | Call | Server | What it runs |
|---|---|---|---|---|
| Page opens | `App.tsx:App`, `live.ts:useLive` | `GET /api/state`, `/api/library`, `/api/events` | `server.py:create_app.events` | First listener also loads the question models: `engine.py:Engine.prepare` |
| Download, Continue | `Screens.tsx:SetupScreen` | `api.ts:api.startSetup` | `server.py:create_app.start_setup` | `engine.py:Engine._run_setup` → `worker.py:download_main` |
| Pause (setup) | `Screens.tsx:SetupScreen` | `api.ts:api.cancelSetup` | `server.py:create_app.cancel_setup` | `engine.py:Engine.cancel` |
| Add recording, or drop files | `Imports.tsx:AddButton`, `DropArea.tsx:DropArea`, `uploads.ts:useUploads` | `api.ts:upload` | `server.py:create_app.add_import` | `engine.py:Engine.add_import` → `engine.py:Engine._run_import` |
| Progress and time left | `Imports.tsx:useImportStatus` | event `progress` | — | `engine.py:Engine._report`, `estimate.py:Estimator.remaining_s` |
| Try again (recording) | `Imports.tsx:ImportRow` | `api.ts:api.retryImport` | `server.py:create_app.retry_import` | `engine.py:Engine.retry_import` |
| Cancel or remove (recording) | `Imports.tsx:ImportRow` | `api.ts:api.removeImport` | `server.py:create_app.remove_import` | `engine.py:Engine.remove_import` |
| Choose a recording | `Library.tsx:Library` | none, address `#/recording/<id>` | — | `selection.ts:useSelection` |
| Table, voices, live words | `Table.tsx:Table`, `Table.tsx:Seat` | `api.ts:api.recording` | `server.py:create_app.recording` | `spoken.ts:shares`, `player.ts:Player.level` |
| Hear or name a voice | `Person.tsx:Person`, `Person.tsx:Person.save` | `api.ts:api.renameSpeaker` | `server.py:create_app.rename_speaker` | `database.py:Database.set_speaker_name` |
| Suggested questions | `AskBox.tsx:AskBox.send` | part of `api.ts:api.recording` | `server.py:create_app.recording` | `database.py:Database.suggestions` |
| Recordings to search | `AskBox.tsx:AskBox.toggle` | none, sent with the question | — | becomes `question_scope` |
| Ask | `AskBox.tsx:AskBox.submit`, `Conversation.tsx:Conversation` | `api.ts:api.ask` | `server.py:create_app.ask` | `engine.py:Engine.add_question` → `engine.py:Engine._run_question` |
| Answer, refusal, error | `QuestionItem.tsx:QuestionItem`, `Answer.tsx:Answer` | `api.ts:api.questions` | `server.py:create_app.questions` | `database.py:Database.questions`; closest lines of a refusal: `engine.py:Engine._closest` |
| Try again (question) | `Conversation.tsx:Conversation` (`onRetry`) | `api.ts:api.retryQuestion` | `server.py:create_app.retry_question` | `engine.py:Engine.retry_question` |
| Cancel or delete a question | `QuestionItem.tsx:QuestionItem` | `api.ts:api.removeQuestion` | `server.py:create_app.remove_question` | `engine.py:Engine.remove_question` |
| Quote, Hear the proof, click on a phrase | `Quote.tsx:Quote`, `Answer.tsx:Answer` | `api.ts:api.recording`, audio address | `server.py:create_app.audio` | `player.ts:Player.play`; the lines come from `locate.py:supporting_lines` |
| Keep, Notes | `Side.tsx:Notes` | `api.ts:api.addNote`, `api.ts:api.notes` | `server.py:create_app.add_note` | `database.py:Database.add_note` |
| Word trail | `Side.tsx:WordTrail` | none | — | `spoken.ts:mentions` |
| Selected words: keep, save the sound | `ClipCutter.tsx:ClipCutter` | `api.ts:clipUrl` | `server.py:create_app.clip` | `exports.py:clip` |
| Full transcript, Show in transcript | `Transcript.tsx:Transcript` | `api.ts:api.recording` | `server.py:create_app.recording` | `database.py:Database.transcript` |
| Correct a line | `Transcript.tsx:Loaded.save` | `api.ts:api.correctLine` | `server.py:create_app.correct_line` | `engine.py:Engine.correct_line`, `corrections.py:corrected` |
| Export | `Transcript.tsx:Export` | `api.ts:exportUrl` | `server.py:create_app.export` | `exports.py:export` |
| Search all recordings | `SearchPage.tsx:SearchPage` | `api.ts:api.search` | `server.py:create_app.search` | `database.py:Database.search` |
| Start with the computer | `Settings.tsx:Settings` | `api.ts:api.setAutostart` | `server.py:create_app.set_autostart` | `autostart.py:switch` |
| Waveform, speed | `Waveform.tsx:Waveform`, `PlayerBar.tsx:PlayerBar` | none | — | `player.ts:Player.seek`; bars from `models.py:loudness_peaks` |
| Rename a recording | `Menu.tsx:Menu` | `api.ts:api.renameRecording` | `server.py:create_app.rename_recording` | `database.py:Database.rename_recording` |
| Delete this recording | `Menu.tsx:Menu.remove` | `api.ts:api.deleteRecording` | `server.py:create_app.delete_recording` | `engine.py:Engine.delete_recording` |
| Quit Audio Q&A | `Menu.tsx:Menu` | `api.ts:api.quit` | `server.py:create_app.quit_application` | `service.py:serve` ends, `engine.py:Engine.stop` |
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
| `recording` | rename of a speaker or recording, corrected line, new suggested question | loads that transcript and its names |
| `notes` | `server.py:create_app.add_note`, `server.py:create_app.delete_note` | loads the notes |
| `problem` | `engine.py:Engine._set_problem` | message above the page while no work is possible |
| `progress` | `engine.py:Engine._report` | status text and bar |
| `setup` | `engine.py:Engine._set_setup` | download screen |
| `closed` | `events.py:EventBus.close` | "Audio Q&A is closed" |

## The two long flows

**A new recording.** `server.py:create_app.add_import` saves the upload → `database.py:Database.add_import` (`queued`) → engine thread takes it → `ingest.py:ingest` (WAV, id = hash of the content) → the model process asks "continue?"; the engine says no if the library has that id → `asr.py:CohereASR.transcribe` → `diarize.py:NemotronDiarizer.diarize` → `align.py:align` → `chunking.py:turn_window_chunks` → `embed.py:HFEmbedder.encode_documents` → `index.py:LibraryIndex.replace_recording` → back in the engine: `database.py:Database.add_recording` stores the transcript and deletes the import in one step → upload deleted → event `added`.

**A question.** `server.py:create_app.ask` → `database.py:Database.add_question` → engine thread (before waiting recordings) → `ollama.py:OllamaRuntime.for_answers` → `models.py:ModelHost.prepare_answers` → `pipeline.py:Pipeline.ask`: `search.py:hybrid` (20 passages; when the question names a person, from the recordings of `speakers.py:person_recordings`, and `speakers.py:speaker_search`) → `models.py:StreamedReranker.score` (best 5) → `lc.py:generate_structured` (each line with its speaker) → `verify.py:check_answer` → back in the engine: `engine.py:outcome_of`, `engine.py:Engine._citations` → `database.py:Database.answer_question` → event `questions`.

## Stored data

Folder: `paths.py:Paths` (Linux `~/.local/share/audio-qa`, or `AUDIOQA_HOME`).

| File | Contents | Written by |
|---|---|---|
| `app.sqlite` | recordings with transcript, loudness and warning, speaker names, imports, questions, scope, citations, notes, suggested questions, lines for the word search, stage costs | `database.py:Database`, only in the server process |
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
| Oldest NVIDIA driver | `MIN_DRIVER` in `gpu_check.py` and `install.sh`; `$minDriver` in `install.ps1` |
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

- L16 `_open` — Start the server if needed and open the browser. This is the menu entry and the default command.
- L23 `_start` — Start without the browser; used at log-in.
- L28 `_autostart` — Switch the start with the computer on or off.
- L34 `_serve` — Run the server in this process.
- L40 `_stop` — Stop the running server.
- L45 `_status` — Print version, address, graphics card and folder. Exit code 1 without a supported card.
- L55 `_shortcut` — Add the menu entry.
- L60 `_size` — Size of a folder as text, or "size unknown".
- L72 `_present` — Does a path exist? Yes also when it cannot be read.
- L82 `_list_models` — Prints the folder and size of each downloaded model of the app that is in the Hugging Face cache.
- L93 `_mention_ollama_model` — Says how to remove the answer model from the user's own Ollama. Looks only at known folders.
- L110 `_uninstall` — Stop, remove the menu entry, with `--delete-library` delete the whole data folder, and say what stays on the computer.
- L131 `main` — Read the arguments and run one of the functions above.

### `audioqa/app/service.py`

One running copy: lock, port, address file, start in the background, stop.

- L29 `_address_file` — Path of `state/server.json`.
- L33 `running_url` — Address of the running copy after a health check of its instance id, or None.
- L42 `_listen` — Open port 47821, or any free port if it is taken.
- L57 `serve` — Take the lock, build engine and app, write the address file, run uvicorn until quit.
- L64 `_serve` — Lock, port, engine and server; `serve` turns file and database errors into a `StartError`.
- L112 `start_in_background` — Start `serve` as a separate process and wait up to 60 s for its address.
- L144 `stop` — Call `/api/quit` and wait until the processes end.
- L156 `_server_processes` — The server process, and on Windows also its launcher.
- L169 `ignore_hangup` — Keep the server alive when the terminal closes.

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
- L50 `create_link` — Windows: write a `.lnk` file for one command of the application.
- L58 `install` — Write the menu entry.
- L71 `remove` — Delete the menu entry.

### `audioqa/app/autostart.py`

Start with the computer: a systemd user service where the session uses `graphical-session.target` (for example Hyprland, GNOME, KDE), else the autostart folder; on Windows the Startup folder.

- L36 `_config` — Folder for settings of the user.
- L40 `_entry` — File in the autostart folder.
- L46 `_unit` — File of the user service.
- L50 `_systemctl` — Run `systemctl --user`; False when it fails.
- L59 `_own_library` — Library folder when `AUDIOQA_HOME` is set.
- L63 `enabled` — Is one of the files there?
- L67 `enable` — Write the service or the entry.
- L87 `disable` — Remove both.
- L95 `switch` — On or off.

### `audioqa/app/tray.py`

Tray icon. Without a tray the application works the same.

- L19 `Actions` — What the menu does.
- L26 `start` — Start the icon for this system; returns the function that removes it.

### `audioqa/app/tray_linux.py`

Tray icon on Linux over D-Bus: `StatusNotifierItem` and `dbusmenu`, no toolkit.

- L24 `TrayItem` — The icon.
- L25 `TrayItem.__init__` — Actions and picture (48 × 48, ARGB).
- L30 `TrayItem.Category` — Property of the interface.
- L34 `TrayItem.Id` — Property of the interface.
- L38 `TrayItem.Title` — Property of the interface.
- L42 `TrayItem.Status` — Property of the interface.
- L46 `TrayItem.IconName` — Property of the interface.
- L50 `TrayItem.IconPixmap` — Property of the interface.
- L54 `TrayItem.ToolTip` — Property of the interface.
- L58 `TrayItem.ItemIsMenu` — Property of the interface.
- L62 `TrayItem.Menu` — Property of the interface.
- L66 `TrayItem.Activate` — Click: open the page.
- L70 `TrayItem.SecondaryActivate` — Middle click: open the page.
- L74 `TrayItem.Scroll` — Not used.
- L78 `TrayMenu` — The menu.
- L79 `TrayMenu.__init__` — Actions and layout number.
- L83 `TrayMenu._properties` — Label and state of one entry.
- L92 `TrayMenu._run` — A click on an entry.
- L105 `TrayMenu.Version` — Property of the interface.
- L109 `TrayMenu.TextDirection` — Property of the interface.
- L113 `TrayMenu.Status` — Property of the interface.
- L117 `TrayMenu.IconThemePath` — Property of the interface.
- L121 `TrayMenu.GetLayout` — All entries.
- L126 `TrayMenu.GetGroupProperties` — Properties of several entries.
- L130 `TrayMenu.GetProperty` — One property.
- L134 `TrayMenu.Event` — The panel reports a click.
- L138 `TrayMenu.EventGroup` — Several events.
- L144 `TrayMenu.AboutToShow` — The menu opens: read the state again.
- L149 `TrayMenu.AboutToShowGroup` — The same for several menus.
- L154 `TrayMenu.LayoutUpdated` — Tell the panel that the menu changed.
- L158 `_call` — One D-Bus call; False on an error.
- L163 `_serve` — Connect, export icon and menu, register again when the panel restarts.
- L190 `run` — Run `_serve` in a thread and wait until it is ready.

### `audioqa/app/tray_windows.py`

Tray icon on Windows (`pystray`).

- L9 `run` — Show the icon.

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

Is there an NVIDIA card with about 8 GB and a driver that is new enough?

- L14 `Gpu` — One card as `nvidia-smi` reports it.
- L22 `GpuStatus` — Supported or not, with the text for the user.
- L28 `GpuStatus.to_dict` — For `/api/state`.
- L32 `list_gpus` — Ask `nvidia-smi`; an empty list on any failure.
- L49 `best_gpu` — The card with the most memory.
- L53 `check` — Status of the best card.

## App: server and jobs

### `audioqa/app/server.py`

HTTP routes. They check input and call the engine or the database; no job logic is here.

- L39 `cache_rule` — Cache header: built files for ever, API never.
- L47 `LocalOnly` — Middleware that refuses other hosts and other web sites, and adds the security headers.
- L48 `LocalOnly.__init__` — Allowed host names with the port.
- L52 `LocalOnly.__call__` — Check Host, Origin and Sec-Fetch headers of each request.
- L73 `Autostart` — Body: on or off.
- L77 `RecordingName` — Body: new name of a recording.
- L81 `LineText` — Body: corrected text of a line.
- L85 `Clip` — Body: a piece of sound.
- L91 `NewNote` — Body: an answer or a quote to keep, with its sound.
- L98 `SpeakerName` — Body of a rename: up to 60 characters.
- L102 `NewQuestion` — Body of a question: 1 to 1000 characters and the recordings to search.
- L107 `download` — Reply that the browser saves as a file.
- L111 `create_app` — Build the FastAPI app: starts and stops the engine, defines all routes, serves the built page.
- L131 `create_app.health` **GET /api/health** — Version and instance id; used to find the running copy.
- L135 `create_app.state` **GET /api/state** — Graphics card, setup and last progress event.
- L140 `create_app.events` **GET /api/events** — Event stream. The first listener starts the early load of the question models.
- L148 `create_app.set_autostart` **PUT /api/autostart** — Switch the start with the computer.
- L156 `create_app.start_setup` **POST /api/setup** — Start or continue the downloads.
- L160 `create_app.cancel_setup` **DELETE /api/setup** — Pause the downloads.
- L164 `create_app.quit_application` **POST /api/quit** — End the event streams and stop the server.
- L169 `create_app.library` **GET /api/library** — All recordings and imports.
- L173 `create_app.add_import` **POST /api/imports** — Check type and size, stream the file to `uploads/`, add the job. Errors: 413, 415, 422, 507.
- L206 `create_app.retry_import` **POST /api/imports/{import_id}/retry** — Queue a failed recording again.
- L210 `create_app.remove_import` **DELETE /api/imports/{import_id}** — Cancel or remove a recording that is not finished.
- L214 `create_app.recording` **GET /api/recordings/{recording_id}** — Transcript lines, speakers with names, loudness.
- L224 `create_app.rename_recording` **PATCH /api/recordings/{recording_id}** — Rename a recording.
- L231 `create_app.correct_line` **PUT /api/recordings/{recording_id}/lines/{position}** — Correct one line; the search is prepared again later.
- L237 `create_app.export` **GET /api/recordings/{recording_id}/export** — Transcript as text or subtitles, or notes as Markdown.
- L243 `create_app.clip` **GET /api/recordings/{recording_id}/clip** — Piece of the audio as a WAV file.
- L252 `create_app.notes` **GET /api/recordings/{recording_id}/notes** — Notes of a recording.
- L257 `create_app.add_note` **POST /api/recordings/{recording_id}/notes** — Keep an answer or a quote.
- L268 `create_app.delete_note` **DELETE /api/notes/{note_id}** — Remove a note.
- L273 `create_app.search` **GET /api/search** — Exact words in all recordings, with speaker names.
- L281 `create_app.rename_speaker` **PUT /api/recordings/{recording_id}/speakers/{speaker}** — Save a name; an empty name restores the default.
- L290 `create_app.delete_recording` **DELETE /api/recordings/{recording_id}** — Delete a recording and what belongs to it.
- L295 `create_app.audio` **GET /api/recordings/{recording_id}/audio** — The WAV file; supports ranges for seeking.
- L303 `create_app.questions` **GET /api/recordings/{recording_id}/questions** — Questions and answers of one recording.
- L316 `create_app.ask` **POST /api/recordings/{recording_id}/questions** — Add a question; no scope means only this recording.
- L324 `create_app.retry_question` **POST /api/questions/{question_id}/retry** — Queue a failed question again; it keeps its place.
- L328 `create_app.remove_question` **DELETE /api/questions/{question_id}** — Cancel or delete a question.

### `audioqa/app/engine.py`

The heart of the application: one thread, one job at a time, setup → questions → recordings → early load. Refusal texts are at the top.

- L44 `outcome_of` — Refusal reason of `verify.py` → `answered`, `not_found`, `unusable` or `unsupported`.
- L54 `sample_of` — Parts of a transcript, spread over the whole length, for suggested questions.
- L70 `Engine` — Owns the job thread, the two worker processes, setup state and progress.
- L71 `Engine.__init__` — Connects the parts. Tests pass fakes for the workers, the runtime, the card and the setup check.
- L101 `Engine.start` — Queue interrupted jobs again, delete stray uploads, start the thread.
- L107 `Engine._remove_stray_uploads` — Delete uploads without an import.
- L113 `Engine.stop` — End the thread and both workers, release the answer model, end an Ollama that the app started.
- L123 `Engine.wake` — Tell the thread to look for work.
- L127 `Engine.prepare` — Ask for an early load of the question models.
- L132 `Engine.cancel` — Stop a job if it runs now, and wait until it has ended. The caller changes the database.
- L141 `Engine.snapshot` — Setup, last progress and problem text for `/api/state`.
- L145 `Engine.ready` — Card supported and setup finished; without it only setup runs.
- L148 `Engine.start_setup` — Request the downloads.
- L155 `Engine.cancel_setup` — Pause the downloads.
- L158 `Engine._loop` — The thread: check setup, then take and run jobs. No exception ends it: see `_pause`.
- L169 `Engine._wait_for_job` — Wait for the next job and mark it as current; clears the problem text, stops the model process after 30 idle minutes.
- L183 `Engine._run` — Run one job. Any exception becomes a failed job; then `_settle`, then the job is no longer current.
- L198 `Engine._settle` — Run the saves that finished jobs still owe (`_owed`). One that fails stays first in the list.
- L203 `Engine._pause` — After an error of the thread itself: tell the page why, wait `RETRY_S`, try again.
- L211 `Engine._set_problem` — Remember and send the reason why no job can run; None when work continues.
- L216 `Engine._next` — Choose the next job. This is where the order is decided.
- L239 `Engine._is_cancelled` — Function that tells a worker call whether to stop.
- L242 `Engine._fail` — Note that a job failed; `_settle` saves it. Does nothing for a cancelled job.
- L246 `Engine._save_failure` — Write the error of a job to the database and tell the page.
- L256 `Engine._report` — Remember and send a progress event.
- L260 `Engine._set_setup` — Change the setup state and send it.
- L264 `Engine._check_setup` — Find what is missing; sets `needed` or `ready`.
- L273 `Engine._run_setup` — Check disk space, download each missing item, check again.
- L293 `Engine._item_progress` — Bytes done of one download.
- L296 `Engine.add_import` — Save a new recording job; stops an early load, because the speech models need the card.
- L306 `Engine._run_import` — Transcribe one file in the model process, answer its "continue?" question, save the result. Always owes a `_discard`, which does nothing when the recording was saved.
- L343 `Engine._remove_strays` — Delete audio files and index entries that no recording of the library uses. Runs at start and after each import.
- L350 `Engine._clean_library` — Removes the remains of deleted text from libraries of older versions, one time.
- L357 `Engine._remove_files` — Remove a recording from the index and delete its WAV.
- L364 `Engine._with_index` — Open the search index for one action. A damaged index is deleted and made again.
- L380 `Engine._unindexed` — Recordings without passages, or with passages that are too long.
- L383 `Engine._find_unindexed` — At start: note which recordings need a new index.
- L386 `Engine._run_index` — Index one recording again when nothing else waits.
- L392 `Engine._index_again` — Index recordings from their saved transcripts. Also runs before a question that needs it. Removes a recording that was deleted in the meantime.
- L407 `Engine.remove_import` — Cancel, delete the entry and the upload.
- L416 `Engine.retry_import` — `failed` → `queued`.
- L423 `Engine.delete_recording` — Cancel a running question about it, then delete database rows, index entries and audio.
- L433 `Engine._run_suggest` — Ask the answer model for six questions about a recording. Runs only when the page is open and nothing else waits.
- L448 `Engine._run_check` — Ask one suggested question. It is shown only when it gets an answer.
- L464 `Engine._with_limit` — Cancel function that also stops after 120 s.
- L468 `Engine.correct_line` — Save a corrected line, drop the old index entries, index again after 20 s or before the next question.
- L484 `Engine._run_prepare` — Load the question models early; a failure is only logged.
- L491 `Engine.add_question` — Save a question, with links for speaker names, and wake the thread.
- L497 `Engine.retry_question` — `failed` → `queued`, without a new entry.
- L504 `Engine.remove_question` — Cancel and delete a question.
- L512 `Engine._names` — Recording names and speaker labels (the name of the user, else "Speaker 2") for a question.
- L516 `Engine._ask_job` — The job for the model process: question, recordings, names and labels, address of the answer model.
- L520 `Engine._run_question` — Index if needed, start Ollama, ask the model process, stop after 120 s, turn the result into an outcome, save it with links for speaker names.
- L574 `Engine._quote` — One quote as it is stored: passage, lines and playback time.
- L579 `Engine._citations` — Quoted lines and playback time of a cited passage, and a second quote when the first one does not cover the answer.
- L586 `Engine._closest` — Citation for a refusal: only when the lines share a content word with the question.

### `audioqa/app/process.py`

Start, talk to and stop a worker process. Texts `CRASHED` and `KILLED`.

- L20 `WorkerProcess` — One process that stays alive between jobs.
- L21 `WorkerProcess.__init__` — Function to run, data folder, optional graphics card.
- L27 `WorkerProcess.running` — Is the process alive?
- L30 `WorkerProcess._start` — Start it with a new pipe (method `spawn`).
- L37 `WorkerProcess.run` — Send one job and yield its messages until `done`. Ends early on cancel or shutdown; raises `JobError` on failure or death.
- L65 `WorkerProcess._ended_by_shutdown` — True when the system ended the models (SIGTERM) and the engine then stops too, as in a logout. The job stays open and starts again later. Waits up to `SHUTDOWN_S`. Linux only.
- L76 `WorkerProcess._reason_of_death` — Killed by the system (memory), full disk, or crashed.
- L85 `WorkerProcess.reply` — Send an answer to a question of the worker.
- L88 `WorkerProcess.stop` — Stop the process and everything it started.

### `audioqa/app/worker.py`

Code that runs inside the two worker processes. Privacy variables are set here.

- L25 `keep_private` — Tracing off, and no proxy for requests to this computer, whatever the settings of the computer are.
- L31 `_start` — Environment, log file, and a thread that ends the worker when the server ends.
- L45 `models_main` — Entry of the model process: offline mode, card, CPU threads, ffmpeg, then wait for jobs.
- L65 `run_model_job` — Job types `prepare`, `ask`, `transcribe` → the matching `ModelHost` method.
- L98 `download_main` — Entry of the download process: `runtime`, `answers`, or a model repository.
- L119 `serve` — Job loop. `JobError` and `IngestError` keep their text; other errors become `UNEXPECTED` and restart the process, or `DISK_FULL`.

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

- L63 `empty_log` — Writes the SQLite log (WAL) into the database and empties it.
- L70 `clean_once` — Rebuild, `VACUUM` and a marker in `application_id`; does nothing when the marker is there.
- L80 `rebuild_lines` — Builds the keyword index of the transcript lines again, so that no deleted words stay in it.
- L84 `Database` — All reads and writes of the application data.
- L85 `Database.__init__` — Create or upgrade the tables; refuses a library of a newer version.
- L97 `Database._connect` — Connection in one transaction, 30 s wait for a lock.
- L108 `Database.clean` — One-time removal of the remains of deleted text.
- L112 `Database._empty_log` — `empty_log` on a new connection.
- L116 `Database.add_recording` — Save transcript, loudness and stage costs, and delete the import, in one step.
- L128 `Database._write_lines` — Fill the word search of one recording.
- L133 `Database._index_old_lines` — At start: fill the word search for recordings of an older version.
- L142 `Database.rename_recording` — New display name.
- L146 `Database.change_transcript` — Replace the transcript after a correction. The search table is rebuilt and the log emptied, so that the old words leave the file.
- L154 `Database.search` — Exact words in all recordings, at most 200 lines. `parts` splits each line into found and other text.
- L169 `Database.recordings` — List for the picker, newest first.
- L174 `Database.recording` — One recording with loudness, without transcript.
- L180 `Database.transcript` — The transcript of one recording.
- L185 `Database.delete_recording` — Also deletes answers that cite it and open questions that include it, then rebuilds the keyword index and empties the log.
- L195 `Database.speakers` — Speaker ids of each recording.
- L202 `Database.speaker_names` — Speaker id → name.
- L207 `Database.set_speaker_name` — Save a name, or delete it when empty.
- L214 `Database.add_import` — New job with status `queued`.
- L218 `Database.imports` — Jobs for the page: `queued`, `running` or `failed`.
- L223 `Database.import_paths` — Upload paths that are still needed.
- L227 `Database.import_` — One job with its path.
- L232 `Database.set_import` — Change status and error.
- L236 `Database.delete_import` — Delete the job.
- L241 `Database.next_import` — Oldest queued recording.
- L246 `Database.add_question` — Save question and scope.
- L255 `Database._question` — Add scope and citations to a row.
- L265 `Database.questions` — All questions of one recording, oldest first.
- L270 `Database.question` — One question.
- L275 `Database.next_question` — Oldest queued question.
- L280 `Database.set_question` — Change status and error.
- L284 `Database.answer_question` — Save outcome, answer, times and citations; nothing if the question was deleted.
- L293 `Database.delete_question` — Delete the question with scope and citations.
- L298 `Database.requeue_interrupted` — `running` → `queued` at start.
- L303 `Database.stage_costs` — Learned stage costs.
- L307 `Database.notes` — Notes of a recording.
- L313 `Database.add_note` — Save a note with its pieces of sound.
- L320 `Database.delete_note` — Delete a note and return its recording.
- L327 `Database.suggestions` — Checked questions of a recording.
- L332 `Database.next_without_suggestions` — Newest recording without suggested questions.
- L337 `Database.add_suggestions` — Save new questions, not checked yet.
- L343 `Database.next_suggestion` — Next question to check, until a recording has three good ones.
- L350 `Database.set_suggestion` — Save the result of the check.

### `audioqa/app/index.py`

`index.sqlite`: the pipeline's `Store` with replace and delete. `EMBEDDER` is the embedding model.

- L18 `LibraryIndex` — Keeps a copy of each indexed text, because the keyword index needs it to delete an entry.
- L19 `LibraryIndex.__init__` — Open the file and add the extra table.
- L34 `LibraryIndex._has_large_blocks` — True for a vector table of an older version.
- L37 `LibraryIndex._shrink_vectors` — Copy the vectors of an older version into a table with small blocks. On an error the old table stays.
- L52 `LibraryIndex.recording_ids` — All recordings in the index.
- L55 `LibraryIndex.is_current` — Has passages, and none is longer than 500 words.
- L60 `LibraryIndex._remove` — Delete one recording from all index tables.
- L71 `LibraryIndex._rebuild_keywords` — Builds the keyword index of the passages again, so that no deleted words stay in it.
- L76 `LibraryIndex._repair` — Remove texts and vectors without a passage, and build the word index again.
- L83 `LibraryIndex.clean` — One-time removal of the remains of deleted text.
- L86 `LibraryIndex.remove_recording` — The same in its own transaction. It rebuilds the keyword index when passages were removed, and empties the log.
- L93 `LibraryIndex.replace_recording` — Delete and write one recording in one transaction.

## App: models and downloads

### `audioqa/app/models.py`

Everything that uses the graphics card, in the model process. Speech models and answer model take turns.

- L40 `loudness_peaks` — 1000 loudness values for the waveform.
- L48 `in_smaller_batches` — Try each batch size until one fits on the card. The memory is freed outside the `except` block, because the error keeps the tensors alive.
- L60 `StreamedReranker` — Pipeline reranker with weights in main memory; each layer goes to the card when it runs.
- L63 `StreamedReranker.__init__` — Load in half precision and set up the streaming.
- L76 `StreamedReranker.score` — Score passages; smaller batches when the card is full. Reports the stage `write` at the end.
- L83 `QuestionEmbedder` — Pipeline embedder on the processor, for questions only.
- L84 `QuestionEmbedder.__init__` — Load in half precision.
- L94 `QuestionEmbedder.encode_queries` — Reports the stage `search`, then embeds.
- L103 `Suggestions` — Reply format for suggested questions.
- L124 `neutral_questions` — Keep questions that claim nothing: a neutral first word, a question mark, not about "the speaker".
- L129 `prompt_size` — Number of tokens of the messages.
- L133 `PromptSizeCheck` — LangChain callback that stops a prompt that is too long before it goes to Ollama.
- L136 `PromptSizeCheck.__init__` — Tokenizer of the reranker, limit in tokens, text for the user.
- L139 `PromptSizeCheck.on_chat_model_start` — Count the tokens of all messages; raises `JobError` above the limit.
- L146 `ModelHost` — Holds the models of this process between jobs.
- L147 `ModelHost.__init__` — Settings, transcriber and index; loads no model.
- L156 `ModelHost.transcribe` — Read, transcribe, find speakers, index. One speech model at a time; half the batch size after a full card during transcription only.
- L202 `ModelHost.index_transcript` — Free the card and index a saved transcript again.
- L207 `ModelHost._add_to_index` — Cut the transcript into passages (`turn500_o2`), embed on the card, write the index.
- L223 `ModelHost.prepare_answers` — Load answer model, embedder and reranker if they are not loaded.
- L244 `ModelHost.suggest` — Let the answer model write questions about a sample of the transcript.
- L252 `ModelHost.ask` — Prepare, then run the pipeline for one question, with a `PromptSizeCheck` on the chat model. Gets recording names, not speaker names.

### `audioqa/app/ollama.py`

The Ollama server and the answer model (`ANSWER_MODEL`, `CONTEXT_TOKENS`, `VERSION`).

- L36 `Download` — Address, checksum and size of one Ollama package.
- L51 `download_for_this_computer` — Package for this system, or None.
- L55 `request` — One JSON call without a proxy.
- L62 `recent` — Is an Ollama version at least `MIN_VERSION`? No when it cannot be read.
- L70 `server_version` — Version of a running Ollama, or `None`.
- L77 `program_version` — Version of an Ollama program, or `None`.
- L88 `responds` — Does an Ollama answer at this address?
- L92 `usable` — Does a server answer, with a version that is new enough?
- L96 `installed_models` — Name and digest of the models of an Ollama server.
- L100 `has_model` — Is the answer model installed there?
- L107 `warn_if_untested` — Writes a warning to the log when the answer model is not the tested one.
- L116 `load_model` — Load the answer model with the right context size.
- L126 `unload_models` — Remove all models from the card before the speech models load.
- L138 `OllamaRuntime` — Find, start and stop Ollama.
- L139 `OllamaRuntime.__init__` — Folders, process id file, and the user's server that the app used.
- L145 `OllamaRuntime.managed_program` — Path of the downloaded copy.
- L149 `OllamaRuntime.program` — Downloaded copy, else `ollama` of the user when its version is new enough.
- L155 `OllamaRuntime.installed` — Is any Ollama available?
- L158 `OllamaRuntime.find` — A server that runs and is new enough: first one that has the answer model.
- L162 `OllamaRuntime.ensure_running` — Address of a running server; starts one on 47822 if there is none, and replaces an old one there.
- L192 `OllamaRuntime.for_answers` — The same address for work with the answer model. Remembers when it is the server of the user, for `release`.
- L197 `OllamaRuntime.release` — Asks the Ollama of the user to take the answer model off the card, when the app used the model there. A check of the installed models does not count. Never fails.
- L206 `OllamaRuntime.stop` — Stop only a server that the app started.
- L216 `stop_process_tree` — End a process and its children, first politely, then by force.

### `audioqa/app/downloads.py`

What setup must download, and how.

- L38 `_stopped` — Error for an interrupted download: full disk or network.
- L43 `Item` — One line of the download screen.
- L49 `items` — The six downloads with their sizes.
- L61 `repositories` — Item id → Hugging Face model.
- L66 `_marker` — File that marks an unfinished model download.
- L70 `_snapshot_complete` — All needed small files and all weight files are there.
- L79 `repository_ready` — Can the pinned version of this model load without a network?
- L95 `missing` — Items that are not ready. Starts Ollama to look for the answer model and warns when it is not the tested one.
- L109 `check_space` — Enough disk for the downloads and 3 GB more?
- L121 `cache_folder` — Folder of one model in the Hugging Face cache.
- L127 `fetch_repository` — Download the pinned version of one model; continues after an interruption.
- L157 `_folder_size` — Bytes in a folder, for the progress.
- L167 `fetch_runtime` — Download, check and unpack Ollama.
- L183 `_download` — One file with resume and checksum.
- L214 `_unpack` — `.zip` or `.tar.zst`.
- L227 `fetch_answer_model` — Let Ollama download the answer model; an end without `success` is an error.

## App: evidence

### `audioqa/app/locate.py`

Which lines of a cited passage support the answer.

- L17 `_words` — Words of three or more characters, without common words.
- L21 `without_labels` — Text without speaker names and without "Speaker 2", so that a name does not count as evidence.
- L26 `shares_words` — Do the lines and a text have a content word in common?
- L31 `Source` — Lines of a transcript with the weight of each word, made one time for all quotes of an answer.
- L32 `Source.__init__` — A rare word counts more.
- L38 `supporting_lines` — Up to three lines that share the rarest words with question and answer, plus up to two to finish the sentence.
- L63 `remaining_lines` — A second group of lines for the words of the answer that the first quote does not contain.

### `audioqa/app/corrections.py`

Corrected transcript lines keep their word times.

- L9 `corrected` — New text for a line: equal words keep their times, changed words share the time between them.

### `audioqa/app/exports.py`

Files that the user can save.

- L21 `labels_of` — Speaker id to shown name.
- L25 `library_labels` — `labels_of` for several recordings, with one read of the speakers.
- L30 `speaker_labels` — Name or `Speaker 1` for each speaker, as on the page.
- L34 `with_names` — Replace "Speaker 2" in a saved answer with the current name.
- L44 `link_speakers` — Replace each speaker name in a text by a link to the voice, for saving. A name that two voices share, and "Will", "May", "Can" or "Do" at the start of a question, stay as text.
- L63 `show_speakers` — Fill the links in the given fields with the current names. A voice of a deleted recording becomes "Speaker".
- L73 `notes_as_markdown` — Notes with times.
- L85 `export` — `txt`, `srt` or `md`.
- L92 `clip` — Piece of a WAV file.

## Web page: state and data

### `audioqa/app/web/src/main.tsx`

Starts React. Data never goes stale by time; events make it load again.

- L13 `client` — Store for server data (React Query).

### `audioqa/app/web/src/App.tsx`

Decides which screen shows, and joins header, conversation and transcript.

- L24 `Page` — Which page covers the answers.
- L26 `App` — State of the page: chosen recording, open page (transcript or search), side panel, settings, message.
- L56 `App.useShortcuts` — Keys: / space T N Ctrl+K Esc.
- L81 `App.keep` — Save a note and open the notes.
- L90 `App.show` — Open the transcript of a recording at a time.
- L95 `App.chooseWord` — Click on a word of a quote: open its word trail.

### `audioqa/app/web/src/api.ts`

All calls to the server and the types of its data. The types must match `server.py` and `database.py`.

- L1 `Recording` — Recording in the picker.
- L9 `Import` — Recording that is not finished.
- L16 `Library` — Recordings and imports.
- L21 `TimedWord` — Text, start and end.
- L23 `Segment` — One transcript line.
- L31 `Speaker` — Id and optional name.
- L36 `RecordingDetail` — Recording with loudness, speakers and lines.
- L43 `NoteClip` — Piece of sound of a note.
- L49 `NewNote` — A note before it is saved.
- L56 `Note` — A saved note.
- L60 `SearchHit` — A line found in all recordings.
- L70 `ExportKind` — File types.
- L72 `Citation` — Source of an answer: playback time, passage, quoted lines.
- L80 `Question` — Question with status, outcome, answer and citations.
- L92 `SetupItem` — One download.
- L99 `Setup` — State of the setup.
- L105 `Progress` — Progress of a recording or a question.
- L109 `AppState` — Answer of `/api/state`.
- L119 `ServerEvent` — All event types.
- L127 `ApiError` — Error with a text for the user.
- L129 `OFFLINE` — Text when the server does not answer.
- L131 `call` — One request; turns failures into `ApiError`.
- L143 `detailOf` — The error text in a reply of the server, or null.
- L152 `errorMessage` — Text from the server, or a general text.
- L156 `json` — Options for a request with a JSON body.
- L162 `api` — One function for each route.
- L163 `api.state` **GET /api/state** — Setup, card and progress.
- L164 `api.startSetup` **POST /api/setup** — Start the downloads.
- L165 `api.cancelSetup` **DELETE /api/setup** — Pause the downloads.
- L166 `api.quit` **POST /api/quit** — Stop the application.
- L167 `api.setAutostart` **PUT /api/autostart** — PUT /api/autostart
- L168 `api.library` **GET /api/library** — Recordings and imports.
- L169 `api.recording` **GET /api/recordings/{id}** — Transcript, names and loudness.
- L170 `api.deleteRecording` **DELETE /api/recordings/{id}** — Delete a recording.
- L171 `api.renameSpeaker` **PUT /api/recordings/{id}/speakers/{speaker}** — Name a speaker.
- L173 `api.retryImport` **POST /api/imports/{id}/retry** — Try a failed recording again.
- L174 `api.removeImport` **DELETE /api/imports/{id}** — Cancel or remove a recording in progress.
- L175 `api.questions` **GET /api/recordings/{id}/questions** — Questions of a recording.
- L176 `api.ask` **POST /api/recordings/{id}/questions** — Ask a question.
- L178 `api.retryQuestion` **POST /api/questions/{id}/retry** — POST /api/questions/{id}/retry
- L179 `api.renameRecording` **GET /api/recordings/{id}** — PATCH /api/recordings/{id}
- L180 `api.correctLine` **PUT /api/recordings/{id}/lines/{line}** — PUT /api/recordings/{id}/lines/{line}
- L181 `api.notes` **GET /api/recordings/{id}/notes** — GET notes.
- L182 `api.addNote` **POST /api/recordings/{id}/notes** — POST a note.
- L183 `api.removeNote` **DELETE /api/notes/{id}** — DELETE a note.
- L184 `api.search` **GET /api/search?q={text}** — GET /api/search
- L185 `api.removeQuestion` **DELETE /api/questions/{id}** — Cancel or delete a question.
- L188 `upload` — Send one file with progress (XMLHttpRequest).
- L204 `exportUrl` — Address of an export.
- L205 `clipUrl` — Address of a piece of sound.

### `audioqa/app/web/src/live.ts`

The event stream.

- L5 `LiveProgress` — Progress with the time when it arrived.
- L6 `Connection` — `connecting`, `open`, `lost` or `closed`.
- L7 `Added` — Event for a finished recording.
- L9 `refresh` — Event → which data loads again.
- L34 `useLive` — Open the stream; returns connection and last progress.

### `audioqa/app/web/src/uploads.ts`

Files on their way to the server.

- L5 `useUploads` — Sends files one after the other and keeps their progress.

### `audioqa/app/web/src/selection.ts`

The chosen recording is in the address (`#/recording/<id>`).

- L3 `read` — Id from the address.
- L5 `subscribe` — Listen to address changes.
- L10 `pinSelection` — Put the shown recording into the address without a history entry.
- L16 `useSelection` — Current id and a function to change it.

### `audioqa/app/web/src/install.ts`

Install the page as an own window; registers `public/sw.js`, which shows `offline.html` when the server does not run.

- L3 `InstallPrompt` — Event of the browser.
- L8 `listeners` — Who waits for changes.
- L10 `setOffer` — Remember or forget the offer of the browser.
- L15 `prepareInstall` — Catch the offer and register the service worker.
- L24 `install` — Show the dialog of the browser.
- L30 `subscribe` — For React.
- L35 `useCanInstall` — Does the browser offer it?

### `audioqa/app/web/src/settings.ts`

Colours, saved in the browser.

- L3 `Theme` — Like the computer, light or dark.
- L6 `listeners` — Who waits for changes.
- L8 `read` — Saved value.
- L13 `applyTheme` — Write it to the page.
- L17 `setTheme` — Save and apply.
- L23 `subscribe` — For React.
- L28 `useTheme` — Current value.

### `audioqa/app/web/src/shortcuts.ts`

Keyboard.

- L6 `nameOf` — Name of a key with Ctrl.
- L11 `useShortcuts` — Run an action for a key; not while the user types or a dialog is open.

### `audioqa/app/web/src/player.ts`

One audio element for the whole page.

- L3 `Piece` — Part of a recording to play.
- L9 `PlayerState` — Recording, time, speed, playing, error.
- L18 `Player` — Plays one recording at a time.
- L28 `Player.constructor` — Connect the audio events to the state.
- L44 `Player.set` — Change the state and tell the components.
- L49 `Player.read` — New time; ends a piece.
- L56 `Player.follow` — Read the time in every frame while sound plays, for the live words.
- L63 `Player.open` — Load another recording if needed.
- L71 `Player.listen` — Connect the loudness meter at the first play.
- L82 `Player.level` — Loudness now, 0 to 1.
- L89 `Player.resume` — Start playing.
- L95 `Player.startFirst` — Start the first piece of the list.
- L104 `Player.next` — Next piece, or stop.
- L110 `Player.play` — Play pieces one after the other. `owner` says which button started it.
- L117 `Player.toggle` — Play or pause.
- L122 `Player.stop` — Stop and forget the list.
- L128 `Player.pauseOrResume` — Space key; False when nothing was started.
- L135 `Player.seek` — Move without starting.
- L143 `Player.close` — Forget a recording that is deleted.
- L151 `Player.setRate` — Playback speed.
- L157 `Player.subscribe` — For `usePlayer`.
- L162 `Player.snapshot` — For `usePlayer`.
- L165 `player` — The one player.
- L167 `usePlayer` — Player state in a component.

### `audioqa/app/web/src/format.ts`

Pure functions for texts and lists. Tested in `format.test.ts`.

- L3 `clock` — Seconds → `1:02:03`.
- L11 `timeLeft` — Seconds → "3 min left".
- L17 `bytes` — Bytes → GB or MB.
- L21 `speakerName` — Given name, or "Speaker 1".
- L28 `speakerColor` — Colour number 0 to 3.
- L37 `Turn` — Paragraph of one speaker.
- L46 `turns` — Lines → paragraphs; a new one after 45 s of one speaker.
- L56 `indexAt` — Last item that starts at or before a time.
- L67 `bars` — Fewer loudness values, keeping the loudest.
- L76 `scopeLabel` — Text for the searched recordings.
- L82 `initials` — Up to two letters of a name.

### `audioqa/app/web/src/proof.ts`

Which words of an answer were really said. It compares words, not meaning.

- L3 `Said` — A phrase with its quote, line, words and times.
- L13 `Part` — Phrase that was said, own word of the app, or plain text.
- L15 `Spot` — One word of a quote.
- L24 `COMMON` — Words that prove nothing.
- L37 `plainWord` — Lower case, without signs.
- L45 `stem` — Without ending.
- L51 `isContent` — Is it worth a mark?
- L56 `wordsOf` — Words of a line with times; shared out when the transcript has none.
- L64 `findSpots` — All content words of the quotes.
- L81 `distinct` — Number of different values.
- L83 `bestSource` — The quote with the most different matching words.
- L91 `explain` — Split an answer into parts. All parts together are the exact answer text.

### `audioqa/app/web/src/spoken.ts`

Lines, words and pieces of sound.

- L13 `Clip` — First and last line of a quote.
- L19 `lineAt` — Line at a time: the newest that has started and not ended.
- L28 `wordAt` — Word at a time.
- L35 `pieceOf` — Sound of some lines.
- L41 `clipOf` — Lines of a citation.
- L48 `joinOverlaps` — Make one quote of quotes that share lines, so that no sound plays two times.
- L58 `shares` — Share of the talking for each speaker.
- L64 `voiceSample` — Up to 8 s of the longest line of a speaker.
- L71 `partsOf` — Everything one speaker says.
- L83 `lengthOf` — Seconds.
- L85 `Mention` — Line and count.
- L90 `mentions` — Lines that contain a word in any form.

## Web page: components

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

- L20 `useNewestInView` — Keep the newest answer at the top while it loads, until the user moves.
- L37 `Conversation` — List of questions; retry deletes the old question and asks again.

### `audioqa/app/web/src/components/Room.tsx`

Left side.

- L27 `Room` — Recording, warning, table, person, transcript button.

### `audioqa/app/web/src/components/Library.tsx`

Choose and add recordings.

- L19 `Library` — Picker, Add button, work in progress.
- L60 `Status` — Text of the running import.

### `audioqa/app/web/src/components/Table.tsx`

The meeting table.

- L14 `CENTER` — Middle of the table.
- L15 `RADIUS` — Distance of the seats.
- L19 `place` — Position of a seat, for any number of voices.
- L24 `Table` — Name of the recording, or the words that are spoken now.
- L73 `SeatProps` — Input of a seat.
- L84 `Seat` — One voice; size shows its share, ring shows its loudness.

### `audioqa/app/web/src/components/Person.tsx`

Chosen voice.

- L15 `Person` — Hear, name, play only this person.
- L20 `Person.save` — Save the name.

### `audioqa/app/web/src/components/Menu.tsx`

Menu with rename, delete, settings and quit.

- L18 `Menu` — See above.
- L23 `Menu.remove` — Hide the recording at once and delete it; it comes back when the server refuses.
- L88 `Item` — One entry.

### `audioqa/app/web/src/components/Settings.tsx`

Settings dialog.

- L13 `RATES` — Playback speeds.
- L29 `Settings` — Colours, speed, start with the computer, install, keys.

### `audioqa/app/web/src/components/Dialog.tsx`

Dialog window.

- L9 `Dialog` — Opens at once; Escape closes it.
- L21 `Content` — Gives the close function to the content.

### `audioqa/app/web/src/components/DropArea.tsx`

Drop files anywhere.

- L3 `DropArea` — See above.

### `audioqa/app/web/src/components/AskBox.tsx`

Question box with the choice of recordings.

- L18 `AskBox` — Text, scope and send button; Enter sends.
- L26 `AskBox.send` — Send a typed or a suggested question.
- L39 `AskBox.submit` — Send, and clear the text on success.
- L44 `AskBox.toggle` — Add or remove a recording; at least one stays.

### `audioqa/app/web/src/components/QuestionItem.tsx`

One question with its state. `STAGES` has the texts.

- L27 `QuestionItem` — Working, failed with retry, answered with sources, or refusal.

### `audioqa/app/web/src/components/Answer.tsx`

Answer or refusal with its quotes.

- L20 `Source` — Quote and its recording.
- L27 `useSources` — Load the recordings of all quotes.
- L39 `sourcesOf` — Quotes of an answer, without shared lines.
- L51 `linesOf` — Lines of a quote.
- L53 `asText` — Text for the clipboard.
- L64 `Answer` — Phrases, buttons, quotes and the proof line.
- L84 `Answer.copy` — Copy with sources.

### `audioqa/app/web/src/components/ProofLine.tsx`

Line from a phrase to the words behind it.

- L15 `route` — Measure the page and make the path.
- L35 `ProofLine` — Draw it, and again when the size changes.

### `audioqa/app/web/src/components/Quote.tsx`

One quote.

- L20 `Group` — Lines of one speaker.
- L29 `groupsOf` — Quote and opened context by speaker.
- L42 `Quote` — Quote with its buttons.
- L48 `Quote.keep` — Keep it as a note.
- L77 `QuoteTurn` — Speech bubble with play button.

### `audioqa/app/web/src/components/Line.tsx`

Words of one transcript line; marks the word that is spoken now.

- L14 `Line` — See above. Each line listens to the player alone, so only the active one is drawn again.

### `audioqa/app/web/src/components/PlayButton.tsx`

Play button that turns into Stop.

- L13 `PlayButton` — See above.

### `audioqa/app/web/src/components/ClipCutter.tsx`

Bar for selected words.

- L8 `Cut` — Selected words with times.
- L21 `numberOf` — Line or word number of an element.
- L23 `ClipCutter` — Play, keep or save exactly these words.

### `audioqa/app/web/src/components/Side.tsx`

Right side: notes and word trail.

- L11 `SideView` — What it shows.
- L21 `piecesOf` — Sound of a note.
- L23 `Side` — Frame with the two views.
- L47 `Notes` — List, export, play all.
- L84 `NoteItem` — One note.
- L115 `WordTrail` — Every time a word was said, by whom.

### `audioqa/app/web/src/components/Transcript.tsx`

Full transcript page.

- L23 `useCited` — Lines that answers use.
- L38 `Transcript` — Load the recording.
- L54 `BackButton` — Back to the answers.
- L62 `Loaded` — Search, correct, export, follow the voice.
- L99 `Loaded.step` — Enter: next result, Shift+Enter: previous.
- L105 `Loaded.choose` — Play from a line, stop, or correct it.
- L114 `Loaded.save` — Send a corrected line.
- L210 `Export` — One file type.

### `audioqa/app/web/src/components/TranscriptTurn.tsx`

Paragraph of one speaker.

- L18 `TranscriptTurn` — Lines as buttons.
- L54 `Correction` — Field for a corrected line.

### `audioqa/app/web/src/components/PlayerBar.tsx`

Player of the transcript page.

- L10 `PlayerBar` — Play, position, speed.
- L17 `PlayerBar.toggle` — Pause, continue or start.

### `audioqa/app/web/src/components/SearchPage.tsx`

Search in all recordings.

- L15 `SearchPage` — Results by recording; a click opens the transcript there.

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

- L12 `Confirm` — Dialog with cancel and one action.

### `audioqa/app/web/src/components/Notice.tsx`

Short message at the bottom.

- L6 `Notice` — Closes by itself after 8 s.

## Pipeline: from file to transcript

### `audioqa/__init__.py`

Public names of the speech pipeline.

### `audioqa/config.py`

Settings with environment overrides (`AUDIOQA_...`): limits, model names, batch size, offline mode.

- L19 `_env_int` — Whole number from the environment, or the default.
- L26 `_env_float` — Number from the environment, or the default.
- L34 `Settings` — Limits: 2 GB, 4 hours. Speech batch 8.
- L60 `Settings.max_upload_bytes` — Upload limit in bytes.

### `audioqa/ingest.py`

Check a file and decode it with ffmpeg to 16 kHz mono WAV.

- L50 `IngestError` — Problem with a file, with a text for the user.
- L55 `Recording` — Id, name, WAV path, length, size.
- L65 `Probe` — Audio tracks and length from the file header.
- L73 `safe_filename` — Base name with only ASCII letters, digits and `._ -`; everything else becomes `_`.
- L91 `is_recording_id` — 16 hexadecimal characters?
- L95 `check_extension` — Refuse other file types.
- L102 `content_hash` — Recording id: start of the SHA-256 of the content. The same file always gets the same id.
- L111 `find_ffmpeg` — `AUDIOQA_FFMPEG`, else ffmpeg on the PATH.
- L118 `wav_duration` — Length from the WAV header.
- L123 `_run_ffmpeg` — Run ffmpeg and return exit code and messages.
- L128 `probe` — Read `Probe` from the messages of ffmpeg.
- L140 `ends_early` — Is the last part of an Ogg, WAV, AVI or WMA file missing?
- L169 `_clock` — Seconds as `m:ss`.
- L174 `_missing_part` — Warning for the user when a part could not be read.
- L188 `_all_microphones` — FFmpeg filter for the mean of all channels.
- L197 `_level` — Loudness of a WAV, 0 to 1.
- L203 `_opposite` — Stereo tracks whose channels cancel each other, from the levels in the messages of ffmpeg.
- L209 `_mix` — ffmpeg options that add all audio tracks. The same run can measure the stereo tracks, so a second run is necessary only when channels cancel each other.
- L221 `decode_to_wav` — Run ffmpeg into a `.part` file, then rename. Fails on the exit code; messages of ffmpeg with exit code 0 are ignored.
- L285 `_store_warning` — Write the warning into the WAV file.
- L298 `wav_warning` — Read the warning from the WAV file.
- L309 `ingest` — All checks, then the WAV from the cache or from ffmpeg.
- L337 `read_wav` — WAV → samples from -1 to 1.

### `audioqa/transcriber.py`

The speech stages in order: ingest, asr, diarize, align.

- L30 `Transcriber` — Speech model and speaker model behind one call.
- L31 `Transcriber.__init__` — Default models, or the ones that are passed in.
- L39 `Transcriber.load` — Load both models. The app does not use it, because both do not fit with the rest.
- L54 `Transcriber.unload` — Free both models.
- L58 `Transcriber.transcribe` — File → `Transcript`, with progress and times for each stage.

### `audioqa/asr.py`

Speech to text with Cohere Transcribe 2.0.

- L34 `resolve_model_path` — Local folder of a Hugging Face model, at its pinned version.
- L40 `merge_unaligned` — Put words without a time between their neighbours.
- L82 `has_sound` — False for a chunk of digital silence.
- L89 `CohereASR` — The speech model.
- L92 `CohereASR.__init__` — Settings only; loads nothing.
- L98 `CohereASR.load` — Load to the card.
- L111 `CohereASR.unload` — Free the card.
- L116 `CohereASR._blocks` — Model inputs with start and length of each row, one hour of audio at a time.
- L136 `CohereASR._decode` — Text and word times of some rows.
- L148 `CohereASR.transcribe` — Samples → words with times, in batches of 35 s parts. English only.

### `audioqa/diarize.py`

Who speaks when, with NVIDIA Nemotron-3-Diarization.

- L30 `build_diarizer` — Model that the setting names.
- L42 `NemotronDiarizer` — The speaker model.
- L45 `NemotronDiarizer.__init__` — Settings only; loads nothing.
- L51 `NemotronDiarizer.load` — Load to the card.
- L62 `NemotronDiarizer.unload` — Free the card.
- L67 `NemotronDiarizer.logits` — Speaker scores for each 10 ms; the whole recording in one call.
- L77 `NemotronDiarizer.logits_in_steps` — The result of `logits` with a small and constant amount of memory.
- L116 `NemotronDiarizer._frames` — Feature frames of one step.
- L130 `NemotronDiarizer.turns_from_logits` — Scores above the threshold → speaker turns, which may overlap.
- L138 `NemotronDiarizer.diarize` — Samples → turns.

### `audioqa/align.py`

Join words and speaker turns.

- L23 `Turn` — Speaker, start, end.
- L29 `speech_per_word` — Seconds that each speaker talks during each word.
- L49 `assign_speakers` — Speaker with the longest overlap, else the nearest turn within 1 s, else the speaker before.
- L83 `sentences` — First word and end of each sentence.
- L92 `settle_overlaps` — Choose the speaker of a word when several people talk during the whole word.
- L112 `repair_sentences` — Give stray words of a sentence to its main speaker.
- L128 `relabel_speakers` — `SPEAKER_00`, `SPEAKER_01`, … in order of first word.
- L139 `align` — Words and turns → transcript lines.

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
- L68 `SmallestStepFull` — Error: out of memory although the steps are already the smallest. A retry cannot help.
- L72 `is_out_of_memory` — True for an out-of-memory error of the graphics card.
- L76 `sync_cuda` — Wait for the card, for correct times.
- L86 `free_gpu` — Give unused memory back.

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

- L24 `Hit` — Passage that a search found.
- L42 `_number_forms` — The other spelling of the numbers 10 to 99.
- L63 `query_words` — Words of the question without possessive endings and contractions.
- L70 `fts_query` — Question → safe keyword query; None when only common words remain.
- L82 `Store` — The index file.
- L83 `Store.__init__` — Open it and load the vector extension.
- L93 `Store._init` — Create the tables.
- L107 `Store._create_vectors` — Create the vector table.
- L111 `Store.close` — Close the file.
- L115 `Store.add_recording` — Row for a recording.
- L118 `Store.add_chunks` — Passages, keyword text and vectors; commits by itself.
- L136 `Store.count` — Number of passages.
- L141 `Store._hits` — Row numbers → `Hit`.
- L148 `Store.bm25_search` — Keyword search, optionally in some recordings.
- L162 `Store.dense_search` — Vector search, one query for each recording.
- L176 `Store.disk_bytes` — Size of the file.

### `audioqa/retrieval/search.py`

Search methods. The app uses `hybrid`.

- L16 `rrf` — Join ranked lists by rank.
- L37 `bm25` — Keyword search only.
- L41 `dense` — Vector search only.
- L45 `hybrid` — 50 from each search, joined with `rrf`. `own` limits both searches to the recordings of a named person.
- L58 `search_global` — One index for all recordings; for evaluation.
- L63 `search_per_recording` — One index for each recording; for evaluation.

### `audioqa/retrieval/embed.py`

Text → vector.

- L15 `EmbedderSpec` — Model name, question template, size.
- L28 `HFEmbedder` — Embedding model from Hugging Face.
- L31 `HFEmbedder.__init__` — Load to a device; `max_length` cuts longer texts.
- L41 `HFEmbedder.unload` — Free the memory.
- L51 `HFEmbedder._encode` — Batches, longest first; vector of the last token.
- L66 `HFEmbedder.encode_documents` — Vectors of passages.
- L69 `HFEmbedder.encode_queries` — Vectors of questions, with the template.
- L72 `HFEmbedder.time_queries` — Time for each question; for evaluation.
- L82 `FakeEmbedder` — Vectors from word hashes, for tests.
- L85 `FakeEmbedder.__init__` — Size of the vectors.
- L89 `FakeEmbedder._vec` — Vector of one text.
- L99 `FakeEmbedder.encode_documents` — Vectors of passages.
- L102 `FakeEmbedder.encode_queries` — Vectors of questions.

### `audioqa/retrieval/rerank.py`

Second, more exact ranking with Qwen3-Reranker.

- L13 `QwenReranker` — Yes/no model for a question and a passage.
- L14 `QwenReranker.__init__` — Load to a device. The app has its own version: `StreamedReranker`.
- L25 `QwenReranker._encode` — Token batch. A long passage loses its end, never the scored suffix.
- L31 `QwenReranker.score` — Share of "yes" for each passage; longer texts are cut.
- L44 `QwenReranker.rerank` — Passages in the new order.
- L55 `rerank_with` — The same for any object with `score`; the app uses this one.

### `audioqa/retrieval/speakers.py`

Search by the speaker names of the user, for questions about a named person.

- L22 `_whole` — Find a text as whole words in the question.
- L26 `_part` — Find one capitalised word of a name in the question.
- L38 `named_speakers` — Speakers that the question names, and the question without the names.
- L62 `searched_recordings` — The given recordings, or all of them when none are given.
- L66 `person_recordings` — Recordings in which a named person speaks. Empty when that is none or all of the searched ones.
- L72 `speaker_search` — Passages in which a named person says the other words of the question.
- L96 `join_speaker` — The normal passages, then at most 2 new ones of `speaker_search`.
- L108 `top_with_speaker` — The best normal passages, then at most 2 passages of the named person.

## Pipeline: from question to answer

### `audioqa/pipeline.py`

One question from search to checked answer.

- L28 `Answer` — Text, citations, refusal reason and times.
- L42 `Pipeline` — Search index, embedder, chat model and reranker together.
- L43 `Pipeline.__init__` — Best 5 of 20 passages. `names` are recording names.
- L58 `Pipeline.retrieve` — Search and rank.
- L65 `Pipeline._chain` — The LangChain steps; no parallel steps, because the index allows one thread.
- L84 `Pipeline._person_note` — The line in the prompt that says which lines are the words of the named person.
- L94 `Pipeline.ask` — Question → `Answer`. A question about a named person searches the recordings of that person first; without an answer it tries all searched recordings.
- L115 `Pipeline._attempt` — One search, one call of the model and the check.

### `audioqa/lc.py`

LangChain parts that `pipeline.py` joins.

- L37 `AnswerModel` — Form of the model's reply.
- L45 `_literal` — Protect braces in the prompt.
- L62 `_prompt` — Chat prompt with a given system text.
- L75 `_distinct_names` — One different name for each recording of the passages.
- L88 `prompt_vars` — Passages and question for the prompt. A passage has recording name, time and text, without speakers.
- L100 `fitting_hits` — Drop the lowest passages until the prompt fits. The first one stays.
- L109 `answer_prompt` — The prompt with speaker labels when labels are given, else the recorded one.
- L113 `parse_with_langchain` — Reply → dictionary; for the comparison tests.
- L120 `verified_tuple` — Checked result; for the comparison tests.
- L126 `AnswerChat` — ChatOllama that also sends `presence_penalty`.
- L131 `AnswerChat._chat_params` — Add `presence_penalty` to the options of the request.
- L138 `make_chat` — Chat model at an Ollama address: no thinking, temperature 0, up to 512 tokens.
- L146 `_FirstToken` — Measures the time to the first token.
- L147 `_FirstToken.__init__` — No time yet.
- L150 `_FirstToken.on_llm_new_token` — Save the time of the first token.
- L155 `_result` — Reply text, times and token counts.
- L161 `generate_client` — Older call without a template; for the comparison tests.
- L171 `structured_chain` — Prompt and model with a fixed reply form.
- L175 `generate_structured` — The call that the app uses. An unusable reply gives None.
- L184 `to_doc` — `Hit` → LangChain document.
- L190 `TranscriptRetriever` — The hybrid search as a LangChain retriever.
- L202 `TranscriptRetriever._get_relevant_documents` — Embed the question and search.
- L212 `HitReranker` — The reranker as a LangChain step.
- L220 `HitReranker.compress_documents` — Rank and keep the best.
- L227 `TopK` — Used without a reranker.
- L233 `TopK.compress_documents` — Keep the first ones.
- L240 `retriever` — Search and ranking together.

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
- L111 `line_label` — Name of a speaker on one line, as the passages show it.
- L115 `speaker_lines` — One line for each speaker change: "Asha: Twenty five euros."
- L121 `make_blocks` — Transcript as numbered blocks.
- L137 `estimate_tokens` — Tokens from the number of characters.
- L141 `unique_turns` — Turns of several passages without repeats.
- L150 `blocks_from_hits` — Blocks from the passages of the search.
- L167 `fit_passages` — Keep what fits in the token budget.
- L184 `fmt_time` — Time as text.
- L189 `render` — Blocks as the text of the prompt.

### `audioqa/verify.py`

Check the citations and decide whether to refuse.

- L25 `says_absent` — True when the answer opens with a statement that the recording does not contain the information.
- L31 `Citation` — Checked source with passage, times and turns.
- L43 `Verified` — Answer or refusal, with the reason.
- L51 `parse_citation` — Accepts `3`, `"3"`, `"[3]"`, `"S3"` or a passage id.
- L73 `verify` — Refuses with `invalid_output`, `model_flag`, `no_valid_citation`, `empty_answer` or `score_floor`. It checks that a source exists, not that it supports the answer.
- L119 `check_answer` — `verify`, and `says_absent` for an answer without a citation.

## Install and release

### `install.sh`

Linux installer and updater.

- L13 `say` — Print a line.
- L14 `fail` — Print an error and stop.
- L16 `check_computer` — System, processor, graphics card and disk space, before anything is installed.
- L43 `find_uv` — Use uv, or install it.
- L54 `download` — One file of the release.
- L58 `main` — Check, download, compare checksums, stop the old copy, install, add the menu entry, open.

### `install.ps1`

Windows installer and updater, same steps.

- L16 `Test-Computer` — Processor, graphics card and disk space.
- L37 `Test-Uv` — Is a suitable uv installed?
- L42 `Get-ReleaseFile` — One file of the release.
- L47 `Invoke-Checked` — Run a program and stop on an error code.

### `audioqa/app/web/notices.ts`

Last step of the web build: writes `static/THIRD_PARTY_NOTICES.txt` with the licence text of each package that the page contains. The build stops when a package has no licence file.

- L4 `Entry` — One package in `package-lock.json`.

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
