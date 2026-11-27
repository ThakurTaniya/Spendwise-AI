"""Central configuration. Values come from environment variables / .env."""
import os
import secrets
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

# Keep Chroma from sending anonymous usage telemetry.
os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")


def _secret_key() -> str:
    """Use SECRET_KEY from .env, or create and reuse a local key file."""
    key = os.getenv("SECRET_KEY", "").strip()
    if key:
        return key
    key_file = BASE_DIR / ".secret_key"
    try:
        if key_file.exists():
            return key_file.read_text().strip()
        key = secrets.token_hex(32)
        key_file.write_text(key)
        return key
    except OSError:
        return secrets.token_hex(32)


def _float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, default))
    except ValueError:
        return float(default)


def _int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, default))
    except ValueError:
        return int(default)


class Config:
    BASE_DIR = BASE_DIR
    SECRET_KEY = _secret_key()

    # Paths
    DATA_PATH = BASE_DIR / "data" / "student_spending.csv"
    MODELS_DIR = BASE_DIR / "models"
    UPLOAD_DIR = BASE_DIR / "uploads"
    CHROMA_DIR = BASE_DIR / "chroma_db"
    DB_PATH = BASE_DIR / "instance" / "spendwise.db"

    # Uploads
    MAX_UPLOAD_MB = _int("MAX_UPLOAD_MB", 16)
    MAX_CONTENT_LENGTH = MAX_UPLOAD_MB * 1024 * 1024 * 4  # request cap (several files)
    MAX_PDF_PAGES = 300

    # Gemini
    GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY", "").strip()
    GEMINI_CHAT_MODEL = os.getenv("GEMINI_CHAT_MODEL", "gemini-3.5-flash").strip()
    GEMINI_EMBEDDING_MODEL = os.getenv("GEMINI_EMBEDDING_MODEL", "gemini-embedding-001").strip()
    GEMINI_TEMPERATURE = _float("GEMINI_TEMPERATURE", 0.3)

    # RAG
    CHUNK_SIZE = _int("CHUNK_SIZE", 1000)
    CHUNK_OVERLAP = _int("CHUNK_OVERLAP", 150)
    RAG_TOP_K = _int("RAG_TOP_K", 4)
    # Cosine distance (0 = identical). Chunks further away than this are discarded.
    RAG_MAX_DISTANCE = _float("RAG_MAX_DISTANCE", 0.65)
    EMBED_BATCH_SIZE = 16

    # Chat
    HISTORY_TURNS = _int("HISTORY_TURNS", 6)
    MAX_MESSAGE_CHARS = 2000

    # Display
    CURRENCY_SYMBOL = os.getenv("CURRENCY_SYMBOL", "₹")
