# AI StudyMate — Windows Local Package

A local-first study assistant for Windows 10/11 built with Streamlit, Ollama (`qwen2.5:3b`), Sentence Transformers, ChromaDB, and SQLite. No paid API key is required.

![AI StudyMate chat interface](assets/chat-demo.gif)

## Quick start
1. Install **64-bit Python 3.11 or 3.12** from https://www.python.org/downloads/ and enable **Add Python to PATH**.
2. Extract this folder to a location where your Windows account can write files.
3. Double-click `start.bat`.
4. On first launch, the script installs Python packages, installs Ollama via `winget` if needed, downloads `qwen2.5:3b`, and downloads the embedding model. This can take time and several GB of disk space.
5. The app opens at http://localhost:8501. Create a separate name/PIN profile for each student sharing this PC.

## Start, stop, restart and status
- `start.bat` — starts Ollama if required, starts Streamlit in the background, starts the 10-minute idle monitor and opens the browser. Running it again does not intentionally start a second tracked Streamlit instance.
- `stop.bat` — stops the AI StudyMate Streamlit process, its idle monitor, and only an Ollama `serve` process that AI StudyMate itself started. It never intentionally stops an independently running Ollama server.
- `restart.bat` — performs the safe stop workflow, then starts the application again.
- `status.bat` — reports Streamlit, Ollama, monitor and last-activity status.

### Ollama 10-minute idle policy
- Any Streamlit interaction while signed in refreshes the activity timestamp.
- After 10 minutes without application activity, the hidden PowerShell monitor stops the Ollama process only if its PID, executable path, command line and process creation time still match the process AI StudyMate launched.
- Every chat request also passes `keep_alive="10m"` to Ollama so even an externally started Ollama server unloads the model after 10 minutes idle.
- If a student asks a question after Ollama has been stopped, AI StudyMate starts Ollama again automatically.
- A running document-indexing or model-generation operation is protected from idle shutdown. `stop.bat` waits for active operations (up to 10 minutes); if work is still running, it aborts shutdown rather than forcefully interrupting it. Run `stop.bat` again after the operation completes.
- If Ollama was already running before AI StudyMate started, it is treated as externally owned and is not stopped by the idle monitor or `stop.bat`.
- The idle monitor checks once per minute, so shutdown occurs approximately 10–11 minutes after the last recorded interaction.

## Features
- **Per-student local profiles:** Protected by a PIN (PIN hash stored, not plaintext).
- **Multi-format ingestion:** PDF, DOCX, TXT, Markdown, and ZIP uploads with `st.status` / `st.spinner` live progress feedback and locked upload controls during indexing.
- **Public webpage import:** Best-effort text import with basic private-network URL blocking.
- **Dual chat modes:**
  - **General question (`__general__`):** Listed first in the selector (`General question · No document retrieval`). Skips ChromaDB retrieval, uses a general academic tutor prompt, and suppresses source citation expanders so citations are never fabricated.
  - **Document-grounded RAG:** Requires selecting one verified, student-owned indexed document. Applies a ChromaDB metadata filter (`doc_id`) and cites filename and chunk numbers.
- **Local embeddings & per-student Chroma collections:** Each student's vectors are isolated in a hashed ChromaDB collection (`student_<sha24>`).
- **SQLite metadata & chat history:** Persists profiles, document metadata (`content_hash`, `vector_doc_id`), and chat history with separate `question_at` and `answer_at` timestamps.

## Architecture highlights

### Chat UX & state lifecycle (`app/app.py`)
- **Fixed bottom composer:** The `Study material` selector, question input, and `Send` button are docked at the bottom of the viewport (`position: fixed`, keyed as `studymate_composer`) and dynamically offset to match the sidebar width.
- **Two-phase pre-stream locking (`pending_chat` + `st.rerun()`):** On form submit, the question and target mode are staged in `st.session_state['pending_chat']` and `chat_streaming` is set to `True` before calling `st.rerun()`. Pass 1 immediately paints `disabled=True` on the selector, question box, `Send`, `Clear Chat`, `Sign out`, and locked navigation tabs; Pass 2 streams the answer and releases locks in `finally:`.
- **Auto-scroll on new turns:** A transcript sentinel (`#studymate-transcript-end`) scrolls the viewport to the bottom automatically when a new question starts streaming so the thinking indicator and incoming answer stay in view.
- **Header & history management:** `Clear Chat` sits on the same right-aligned row as `StudyMate Chat` and requires confirmation before deleting only the signed-in student's chat records.
- **Live 1s status sync:** Both `render_navigation()` and `render_page_content()` run as `@st.fragment(run_every="1s")` so cross-session operation leases stay reflected in the UI.

### RAG, retrieval & bounded continuation (`app/rag.py`)
- **Explicit general vs. RAG boundary:** `GENERAL_DOC_SENTINELS = {None, '', '__general__'}` cleanly routes general questions away from ChromaDB rather than allowing unfiltered vector fallbacks.
- **Student ownership verification:** Before any vector query, `selected_doc_id` is verified against the signed-in student's SQLite document records.
- **Retrieval modes:**
  - Broad overview questions (`document_overview`) sample up to `OVERVIEW_TOP_K = 8` representative chunks across the beginning, middle, and end of the document without loading the entire document into memory.
  - Specific questions (`semantic_search`) retrieve up to `TOP_K = 5` chunks using normalized Sentence Transformer embeddings.
- **Bounded continuation (`_generate_complete_answer`):** If Ollama stops due to `done_reason == 'length'`, the app automatically issues up to `MAX_CONTINUATIONS = 2` continuation turns (without repeating prior content). Answers that still hit the limit are flagged as incomplete and are not saved as completed responses.

### Operation locking & concurrency
- Navigation uses three individually controlled sidebar buttons: **Chat**, **Add study material**, and **My materials** (centralized in `app/navigation.py`).
- A cross-process OS-level mutex (`state/operation.guard`) plus status metadata (`state/operation.lock`) serializes indexing, chat inference, and library deletion/clear operations:
  - During **chat**, **Chat** remains available while **Add study material** and **My materials** are locked.
  - During **indexing**, **Chat** is locked while **Add study material** and **My materials** remain available (**My materials** is read-only: delete and clear-all actions are disabled).
  - During **deletion/clear**, **My materials** remains available while **Chat** and **Add study material** are locked.
- Backend lock acquisition remains authoritative if a user action races with a 1-second UI refresh.

## Local data and persistence
All application data is stored in `data/`:
- `studymate.sqlite3`: profiles, document metadata, and chat history.
- `chroma/`: vector index, with a separate collection per student.

Lifecycle scripts do not delete or modify `data/`. Back up the complete `data/` folder while the application is stopped. Deleting it removes local profiles, chat history, and indexes. In this package version, original uploaded source files are processed in memory; indexed text/chunks and metadata are retained, but original PDF/DOCX files are not copied into a persistent student file library.

Runtime process IDs, activity timestamps, and ownership metadata are stored under `state/`; logs are stored under `logs/`. These are operational files, not student records.

## CPU-only performance defaults
- Conservative Ollama defaults: one parallel request, one loaded model, 2,560-token context (`LLM_CONTEXT`), 1,100-token output limit (`LLM_MAX_TOKENS`), `keep_alive="10m"`, and `num_thread=4`.
- Sentence Transformers runs on CPU and embeds in batches of four (`EMBED_BATCH_SIZE`).
- New uploads use sentence/paragraph-aware chunking at 650 characters with 100-character overlap (`CHUNK_SIZE` / `CHUNK_OVERLAP`), PDF page tracking, and SQLite FTS5 hybrid search (`TOP_K = 4`). Existing ChromaDB vectors remain readable without forced re-indexing and fall back cleanly to dense-only search and `chunk N` citations.

## Important notes
- This is a local prototype suitable for pilot testing, not a hardened institutional deployment. A PIN is local profile separation, not enterprise identity management or disk encryption. Use separate Windows accounts for stronger isolation on shared machines.
- The lock is a local single-instance coordination mechanism, not a distributed lock for multiple machines or multiple independent installations sharing the same `data/` directory over a network.
- Existing old documents without `vector_doc_id` remain visible in **My materials** but must be re-indexed before they can be selected for document-grounded chat. Clear-all removes all vectors in the signed-in student's collection.
- The LLM and embedding model downloads require internet on first setup. Once downloaded, Q&A can run offline, provided Ollama and the models remain installed.
- Qwen 2.5 3B can be slow on CPU-only machines. Performance depends on RAM, CPU/GPU, and available disk space. 8 GB RAM is a practical minimum; 16 GB or more is preferable.
- ZIP ingestion reads supported files without extracting them to disk and applies file-count and expanded-size limits. Nested ZIPs are not recursively processed.
- Website import is best-effort. Do not import private, authenticated, or sensitive pages. Network filtering is basic and is not a substitute for a production-grade SSRF-isolated fetch service.
- RAG and general-mode answers can still be wrong. Verify important academic or safety-critical information against the original material.

## Troubleshooting
- **Python not found:** install Python 3.11/3.12 and reopen PowerShell.
- **Ollama not found:** install from https://ollama.com/download/windows, then rerun `start.bat`.
- **Model download fails:** run `ollama pull qwen2.5:3b` in a terminal and rerun the app.
- **Port 8501 busy:** close the other Streamlit process or change `--server.port 8501` in `start.ps1`.
- **Low memory:** close other applications. For lower-memory computers, change `MODEL_NAME` in `app/config.py` to a smaller Ollama model and pull that model before launch.

## Tests
Lifecycle locking, nested leases, exception cleanup, cross-thread/process exclusion, retrieval selection, and chat UI layout contracts (including `transcript = st.container()`, `key='studymate_composer'`, `key='selected_vector_doc_id'`, `st.text_input(`, and `position: fixed`) are covered by unit/contract tests in `tests/`.