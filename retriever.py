"""
ACRAGE Hybrid Retriever
Combines FAISS (dense semantic) and BM25 (sparse keyword) retrieval
with Reciprocal Rank Fusion (RRF) for robust document ranking.
"""

import json
import pickle
from collections import defaultdict
from pathlib import Path
from typing import Optional

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

from config import (
    BM25_INDEX_PATH,
    EMBEDDING_MODEL,
    FAISS_INDEX_PATH,
    METADATA_PATH,
    RRF_K,
    TOP_K,
)


# ---------------------------------------------------------------------------
# Lazy-loaded singletons — loaded once on first retrieval call
# ---------------------------------------------------------------------------

_faiss_index = None
_bm25 = None
_metadata: Optional[list] = None
_embed_model: Optional[SentenceTransformer] = None


def _ensure_indices_loaded() -> None:
    global _faiss_index, _bm25, _metadata

    if not FAISS_INDEX_PATH.exists():
        raise FileNotFoundError(
            f"FAISS index not found at {FAISS_INDEX_PATH}. "
            "Run 'python ingest.py' first to build the search indices."
        )

    if _faiss_index is None:
        _faiss_index = faiss.read_index(str(FAISS_INDEX_PATH))

    if _bm25 is None:
        with open(BM25_INDEX_PATH, "rb") as f:
            _bm25 = pickle.load(f)

    if _metadata is None:
        with open(METADATA_PATH, "r", encoding="utf-8") as f:
            _metadata = json.load(f)


def _get_embed_model() -> SentenceTransformer:
    global _embed_model
    if _embed_model is None:
        _embed_model = SentenceTransformer(EMBEDDING_MODEL)
    return _embed_model


# ---------------------------------------------------------------------------
# Hybrid retrieval with RRF
# ---------------------------------------------------------------------------

def retrieve_hybrid(query: str, top_k: int = TOP_K) -> list[dict]:
    """
    Retrieve the top-k most relevant document chunks for a query using
    Reciprocal Rank Fusion over FAISS (semantic) and BM25 (keyword) results.

    Args:
        query: Natural language query string.
        top_k: Number of results to return.

    Returns:
        List of chunk metadata dicts, each with an added 'rrf_score' field,
        sorted by RRF score descending.
    """
    _ensure_indices_loaded()

    candidate_k = top_k * 3  # Retrieve more candidates before fusion

    # ------------------------------------------------------------------
    # FAISS Dense Retrieval
    # ------------------------------------------------------------------
    model = _get_embed_model()
    query_vec = model.encode([query], normalize_embeddings=True).astype(np.float32)
    # query_vec shape: (1, dim)

    faiss_scores, faiss_indices = _faiss_index.search(query_vec, candidate_k)
    # faiss_indices shape: (1, candidate_k); faiss_scores: (1, candidate_k)
    faiss_results = [
        (int(idx), float(score))
        for idx, score in zip(faiss_indices[0], faiss_scores[0])
        if idx >= 0  # FAISS returns -1 when fewer results exist than requested
    ]

    # ------------------------------------------------------------------
    # BM25 Sparse Retrieval
    # ------------------------------------------------------------------
    tokenized_query = query.lower().split()
    bm25_scores_arr = _bm25.get_scores(tokenized_query)  # numpy array, length = corpus size

    # argsort descending; kind="stable" for deterministic ordering on ties
    bm25_top_indices = np.argsort(-bm25_scores_arr, kind="stable")[:candidate_k]
    bm25_results = [
        (int(idx), float(bm25_scores_arr[idx]))
        for idx in bm25_top_indices
    ]

    # ------------------------------------------------------------------
    # Reciprocal Rank Fusion
    # RRF score = sum(1 / (k + rank)) across all ranked lists
    # rank is 1-indexed (rank 1 = best result)
    # ------------------------------------------------------------------
    rrf_scores: dict[int, float] = defaultdict(float)

    # FAISS rank list (already sorted by score desc from faiss.search)
    for rank, (chunk_id, _) in enumerate(faiss_results, start=1):
        rrf_scores[chunk_id] += 1.0 / (RRF_K + rank)

    # BM25 rank list (sorted by score desc)
    bm25_sorted = sorted(bm25_results, key=lambda x: x[1], reverse=True)
    for rank, (chunk_id, _) in enumerate(bm25_sorted, start=1):
        rrf_scores[chunk_id] += 1.0 / (RRF_K + rank)

    # Sort by fused score descending, take top_k
    top_chunk_ids = sorted(rrf_scores, key=rrf_scores.get, reverse=True)[:top_k]

    # Build result list with metadata
    results = []
    for chunk_id in top_chunk_ids:
        chunk_meta = dict(_metadata[chunk_id])  # shallow copy
        chunk_meta["rrf_score"] = round(rrf_scores[chunk_id], 6)
        results.append(chunk_meta)

    return results
