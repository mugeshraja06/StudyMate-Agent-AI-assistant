# AI StudyMate — Tech Stack & Algorithms (E2E)

## Tech Stack & Tools (E2E)
- **UI & Web Server:** Streamlit (`1.69`, `@st.fragment` 1s polling, custom fixed-composer CSS/JS)
- **Local LLM Serving:** Ollama (`qwen2.5:3b`, streaming HTTP API, `keep_alive="10m"`)
- **Embedding Model:** Sentence Transformers (`all-MiniLM-L6-v2`, CPU-only, batch size `4`)
- **Vector Database:** ChromaDB (`PersistentClient`, per-student collections `student_<sha24>`)
- **Relational & Keyword DB:** SQLite 3 (`studymate.sqlite3` + built-in **FTS5** virtual table)
- **Document & Web Extraction:** PyMuPDF (`fitz`) for PDFs, `python-docx` for DOCX, `trafilatura` + `requests` for URLs, stdlib `zipfile` for in-memory ZIPs
- **OS & Lifecycle:** Windows PowerShell scripts (`start.ps1`, `stop.ps1`, `monitor.ps1`, `status.ps1`), `msvcrt` / `fcntl` file mutex locking
- **Testing:** Python `unittest` (unit, DB, lifecycle, retrieval, and UI contract tests)

## Algorithms & Core Techniques (E2E)
- **Auth & Security:**
  - **PBKDF2-HMAC-SHA256** (240,000 iterations + 16-byte random salt) for PIN hashing
  - **Constant-time compare** (`secrets.compare_digest`) for PIN verification
  - **SHA-256** for document deduplication (`content_hash`) and collection isolation
  - **Basic SSRF guard** (DNS resolution + private/loopback/reserved IP blocking + redirect final-URL check)
  - **ZIP safety checks** (file-count cap, uncompressed size cap, path traversal & symlink rejection)
- **Chunking & Parsing:**
  - **Paragraph- & sentence-aware sliding-window chunking** (`650` chars, `100` overlap, word-boundary tail)
  - **Page-boundary flushing** using PyMuPDF `[Page N]` markers for accurate page metadata
- **Retrieval & Ranking:**
  - **Normalized dense embeddings + HNSW cosine similarity search** (ChromaDB)
  - **BM25 lexical search** with **Porter stemming** (`tokenize='porter unicode61'`, SQLite FTS5)
  - **Reciprocal Rank Fusion (RRF)** (`1 / (60 + rank)`) merging dense + BM25 rankings (`TOP_K = 4`)
  - **Weak-match thresholding** (skips LLM when no BM25 hit and cosine distance `> 0.78`)
  - **Fuzzy intent matching** (`difflib.SequenceMatcher`, ratio `≥ 0.78`) to detect broad overview questions (typo-tolerant)
  - **Deterministic evenly spaced sampling** (`OVERVIEW_TOP_K = 8`) for start/middle/end document summaries
- **Generation & Memory:**
  - **Document-scoped sliding-window chat memory** (`MAX_HISTORY_TURNS = 3`, `MAX_HISTORY_CHARS = 1400`, oldest-first trimming)
  - **Bounded auto-continuation** (up to `2` extra passes when `done_reason == 'length'`)
  - **Low-temperature grounded prompting** (`temperature = 0.2`, `num_ctx = 2560`, `num_predict = 1100`)
- **Concurrency & Lifecycle:**
  - **Cross-process non-blocking OS file mutex** (`operation.guard`) + thread lock + JSON status lease
  - **Process ownership verification** (PID + executable path + command line + creation timestamp) before idle shutdown (`600s` timeout)
