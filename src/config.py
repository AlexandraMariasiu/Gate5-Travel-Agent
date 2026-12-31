import os
from pathlib import Path

PROTOTYPE_CITY = "Rome"

BASE_DIR = Path(__file__).resolve().parent.parent


def _load_dotenv(env_path: Path) -> None:
    """Load simple KEY=VALUE pairs from a local .env file without overriding shell env vars."""
    if not env_path.is_file():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[7:].strip()
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
            value = value[1:-1]
        if key:
            os.environ.setdefault(key, value)


_env_file_setting = os.getenv("GATE5_ENV_FILE")
if _env_file_setting is None:
    _load_dotenv(BASE_DIR / ".env")
elif _env_file_setting.strip():
    _load_dotenv(Path(_env_file_setting.strip()))
RAG_SOURCES_DIR = BASE_DIR / "data" / "rag_sources"
CHROMA_DB_DIR = BASE_DIR / "chroma_db"
RAG_COLLECTION_NAME = "travel_notes"
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
RAG_CHUNKING_STRATEGY = "fixed_words"
RAG_WORD_CHUNK_SIZE = 300
RAG_WORD_CHUNK_OVERLAP = 50
RAG_CHUNK_SIZE = 800
RAG_CHUNK_OVERLAP = 120
RAG_TOP_K = 4
# Tuned against ChromaDB cosine scores: Rome queries >= 0.45, off-topic <= 0.31
RAG_MIN_SCORE = 0.40
# Retrieval mode: "dense" (default), "hybrid" (Dense + BM25 RRF), or "hybrid_rerank"
RAG_RETRIEVAL_MODE = "dense"
RAG_RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
RAG_CANDIDATE_K = 10

# SLM configuration
SLM_MODEL = os.getenv("GATE5_SLM_MODEL", "").strip() or "qwen2.5-3b-instruct"

# MCP client limits (Milestone 2 guardrails)
MCP_TOOL_TIMEOUT_SECONDS = 10.0
MCP_STARTUP_TIMEOUT_SECONDS = 60.0
MCP_MAX_TOOL_CALLS_PER_TURN = 8