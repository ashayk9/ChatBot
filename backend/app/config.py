"""
config.py — Environment-based configuration.

All paths, model names, and tuning parameters loaded from .env file.
"""

import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# Base paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.getenv("DATA_DIR", str(BASE_DIR / "data")))

# ChromaDB
CHROMA_DIR = os.getenv("CHROMA_DIR", str(DATA_DIR / "chroma"))

# SQLite FTS
FTS_DB_PATH = os.getenv("FTS_DB_PATH", str(DATA_DIR / "fts.sqlite"))

# Embedding & re-ranking models
DENSE_MODEL = os.getenv("DENSE_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
RERANKER_MODEL = os.getenv("RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")

# ChromaDB collection names
REFRIGERATOR_COLLECTION = os.getenv("REFRIGERATOR_COLL", "partselect_refrigerator")
DISHWASHER_COLLECTION = os.getenv("DISHWASHER_COLL", "partselect_dishwasher")

# Retrieval scoring weights
EXACT_SCORE = float(os.getenv("EXACT_SCORE", "2.0"))
BM25_BASE = float(os.getenv("BM25_BASE", "1.0"))
BM25_SCALE = float(os.getenv("BM25_SCALE", "0.6"))
DENSE_SCALE = float(os.getenv("DENSE_SCALE", "0.8"))

# LLM (Groq — OpenAI-compatible API)
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")

# Agent
MAX_RETRIES = int(os.getenv("MAX_RETRIES", "1"))
PRIMARY_K = int(os.getenv("PRIMARY_K", "8"))
RETRY_K = int(os.getenv("RETRY_K", "12"))
SKIP_EVAL = os.getenv("SKIP_EVAL", "false").lower() in ("true", "1", "yes")
