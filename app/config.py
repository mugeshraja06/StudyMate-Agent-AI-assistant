from pathlib import Path
import os

ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = Path(os.environ.get("STUDYMATE_DATA", ROOT / "data"))
DB_PATH = DATA_ROOT / "studymate.sqlite3"
CHROMA_ROOT = DATA_ROOT / "chroma"
UPLOAD_ROOT = DATA_ROOT / "students"
MODEL_NAME = os.environ.get("STUDYMATE_LLM", "qwen2.5:3b")
EMBED_MODEL = os.environ.get("STUDYMATE_EMBED", "sentence-transformers/all-MiniLM-L6-v2")
MAX_UPLOAD_MB = 100
MAX_ZIP_UNCOMPRESSED_MB = 300
MAX_ZIP_FILES = 100
CHUNK_SIZE = 650  # Applies to new uploads; existing stored chunks remain untouched.
CHUNK_OVERLAP = 100
TOP_K = 4
OVERVIEW_TOP_K = 8
EMBED_BATCH_SIZE = 4
LLM_CONTEXT = 2560
LLM_MAX_TOKENS = 1100
MAX_HISTORY_TURNS = 3
MAX_HISTORY_CHARS = 1400
MAX_DENSE_DISTANCE = 0.78  # Weak-match cutoff when keyword (FTS5) finds no hit.
OLLAMA_KEEP_ALIVE = "10m"
IDLE_SECONDS = 10 * 60
