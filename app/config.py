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
CHUNK_SIZE = 220  # Existing stored chunks are retained; no re-indexing required.
CHUNK_OVERLAP = 40
TOP_K = 5
OVERVIEW_TOP_K = 8
EMBED_BATCH_SIZE = 8
LLM_CONTEXT = 4096
LLM_MAX_TOKENS = 1500
