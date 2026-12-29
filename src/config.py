import os
from pathlib import Path

PROTOTYPE_CITY = "Rome"

BASE_DIR = Path(__file__).resolve().parent.parent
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