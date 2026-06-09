"""
ACRAGE Configuration
Single source of truth for all constants, paths, and API key loading.
"""
import os
import pathlib
from dotenv import load_dotenv

load_dotenv()

# --- Model Configuration ---
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
GROQ_MODEL = "llama-3.3-70b-versatile"

# --- Chunking ---
CHUNK_SIZE = 512     # characters
CHUNK_OVERLAP = 50   # characters

# --- Retrieval ---
TOP_K = 5
RRF_K = 60  # Reciprocal Rank Fusion constant (empirically optimal per Cormack et al. 2009)

# --- Evaluation & Routing ---
RELEVANCE_THRESHOLD = 0.6   # weighted-relevant fraction required to proceed to generation
MAX_REWRITE_ATTEMPTS = 2    # hard cap on corrective rewrite cycles

# --- API Rate Limiting ---
GROQ_SLEEP_SECONDS = 2      # sleep between Groq calls (free tier: 30 RPM)
GROQ_MAX_RETRIES = 3        # max retry attempts on API errors
GROQ_INITIAL_BACKOFF = 2    # seconds; doubles on each retry

# --- API Key ---
# Loaded lazily so that ingest.py (which doesn't call Groq) works without the key.
# evaluator.py validates the key when the Groq client is first constructed.
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")

# --- File Paths ---
ROOT_DIR = pathlib.Path(__file__).parent
KNOWLEDGE_BASE_DIR = ROOT_DIR / "knowledge_base"
INDICES_DIR = ROOT_DIR / "indices"
FAISS_INDEX_PATH = INDICES_DIR / "faiss.index"
BM25_INDEX_PATH = INDICES_DIR / "bm25.pkl"
METADATA_PATH = INDICES_DIR / "metadata.json"
