from pathlib import Path
import os

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

CHROMA_DIR = PROJECT_ROOT / "src" / "chroma_langchain_db"
KB_DIR = PROJECT_ROOT / "knowledge-base"
ORDERS_PATH = PROJECT_ROOT / "data" / "orders.json"
EVAL_FILE = PROJECT_ROOT / "evaluation" / "visible-cases.json"
CUSTOM_EVAL_FILE = PROJECT_ROOT / "evaluation" / "custom-cases.json"

COLLECTION_NAME = "example_collection"
EMBEDDING_MODEL = os.getenv(
    "EMBEDDING_MODEL",
    "google_genai:gemini-embedding-001",
)

CHAT_PROVIDER = os.getenv("CHAT_PROVIDER", "openrouter").strip().lower()
CHAT_MODEL = os.getenv(
    "CHAT_MODEL",
    "google/gemma-4-31b-it:free" if CHAT_PROVIDER == "openrouter"
    else "gemini-3.5-flash-lite",
).strip()


CANCELLATION_WINDOW_MINUTES = 30
TERMINAL_NON_DELIVERY_STATUSES = {"cancelled", "returned"}

LOG_DIR = PROJECT_ROOT / "logs"
DEFAULT_LOG_LEVEL = "INFO"
DEFAULT_LOG_FILE = LOG_DIR / "agent.log"
LOG_MAX_TOOL_RESULT_CHARS = 2000

API_HOST = os.getenv("API_HOST", "127.0.0.1")
API_PORT = int(os.getenv("API_PORT", "8000"))
API_BASE_URL = f"http://{API_HOST}:{API_PORT}"

STREAMLIT_ORIGINS = [
    "http://localhost:8501",
    "http://127.0.0.1:8501",
]
