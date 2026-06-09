"""
ACRAGE Ingest Pipeline
Loads markdown documents, chunks them, builds FAISS (dense) and BM25 (sparse) indices.
Run this once before using main.py: python ingest.py
"""

import json
import pickle
import sys
from pathlib import Path

import faiss
import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

from config import (
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    EMBEDDING_MODEL,
    FAISS_INDEX_PATH,
    BM25_INDEX_PATH,
    INDICES_DIR,
    KNOWLEDGE_BASE_DIR,
    METADATA_PATH,
)


# ---------------------------------------------------------------------------
# Text Splitter
# ---------------------------------------------------------------------------

SEPARATORS = ["\n\n", "\n", ". ", "! ", "? ", "; ", " ", ""]


def _split_text(text: str, chunk_size: int, chunk_overlap: int, separators: list[str]) -> list[str]:
    """
    Recursively splits text using a hierarchy of separators to produce chunks
    no longer than chunk_size characters, with chunk_overlap char overlap.
    """
    if len(text) <= chunk_size:
        return [text.strip()] if text.strip() else []

    # Find the first separator that appears in the text
    chosen_sep = ""
    for sep in separators:
        if sep and sep in text:
            chosen_sep = sep
            break

    # Split on chosen separator
    parts = text.split(chosen_sep) if chosen_sep else [text]

    chunks: list[str] = []
    current = ""

    for part in parts:
        candidate = (current + chosen_sep + part) if current else part
        if len(candidate) <= chunk_size:
            current = candidate
        else:
            # Flush current buffer
            if current.strip():
                chunks.append(current.strip())
            # Part itself may be too large — recurse with remaining separators
            remaining_seps = separators[separators.index(chosen_sep) + 1:] if chosen_sep in separators else [""]
            if len(part) > chunk_size:
                sub_chunks = _split_text(part, chunk_size, chunk_overlap, remaining_seps)
                chunks.extend(sub_chunks)
                current = ""
            else:
                current = part

    if current.strip():
        chunks.append(current.strip())

    # Apply overlap: prepend last chunk_overlap chars of the previous chunk
    if chunk_overlap > 0 and len(chunks) > 1:
        overlapped = [chunks[0]]
        for i in range(1, len(chunks)):
            tail = overlapped[-1][-chunk_overlap:]
            overlapped.append(tail + chunks[i])
        return overlapped

    return chunks


def chunk_document(text: str, source: str) -> list[dict]:
    """
    Returns a list of chunk dicts: {source, text}
    """
    raw_chunks = _split_text(text, CHUNK_SIZE, CHUNK_OVERLAP, SEPARATORS)
    return [{"source": source, "text": chunk} for chunk in raw_chunks if chunk]


# ---------------------------------------------------------------------------
# Main ingestion
# ---------------------------------------------------------------------------

def load_documents() -> list[dict]:
    """Load all .md files from the knowledge base directory."""
    if not KNOWLEDGE_BASE_DIR.exists():
        print(f"ERROR: Knowledge base directory not found: {KNOWLEDGE_BASE_DIR}")
        sys.exit(1)

    md_files = sorted(KNOWLEDGE_BASE_DIR.glob("*.md"))
    if not md_files:
        print(f"ERROR: No .md files found in {KNOWLEDGE_BASE_DIR}")
        sys.exit(1)

    documents = []
    for path in md_files:
        text = path.read_text(encoding="utf-8")
        documents.append({"source": path.name, "text": text})
        print(f"  Loaded: {path.name} ({len(text):,} chars)")

    return documents


def build_indices(documents: list[dict]) -> None:
    """
    Chunk all documents, then build FAISS and BM25 indices.
    Saves all artefacts to INDICES_DIR.
    """
    # --- Chunk ---
    all_chunks: list[dict] = []
    for doc in documents:
        chunks = chunk_document(doc["text"], doc["source"])
        all_chunks.extend(chunks)

    # Assign global chunk IDs
    for i, chunk in enumerate(all_chunks):
        chunk["chunk_id"] = i

    print(f"\nChunked into {len(all_chunks)} chunks from {len(documents)} files.")

    # --- Embed ---
    print(f"\nLoading embedding model: {EMBEDDING_MODEL}")
    print("(First run may download ~90MB model weights — cached afterwards)")
    model = SentenceTransformer(EMBEDDING_MODEL)

    texts = [chunk["text"] for chunk in all_chunks]
    print("Generating embeddings...")
    embeddings = model.encode(
        texts,
        normalize_embeddings=True,  # enables cosine similarity via inner product
        show_progress_bar=True,
        batch_size=32,
    )
    embeddings = embeddings.astype(np.float32)  # FAISS requires float32

    # --- FAISS Index ---
    dim = embeddings.shape[1]
    faiss_index = faiss.IndexFlatIP(dim)  # inner product = cosine for normalized vecs
    faiss_index.add(embeddings)

    INDICES_DIR.mkdir(parents=True, exist_ok=True)
    faiss.write_index(faiss_index, str(FAISS_INDEX_PATH))
    print(f"FAISS index saved: {FAISS_INDEX_PATH} ({faiss_index.ntotal} vectors, dim={dim})")

    # --- BM25 Index ---
    tokenized_corpus = [chunk["text"].lower().split() for chunk in all_chunks]
    bm25 = BM25Okapi(tokenized_corpus)

    with open(BM25_INDEX_PATH, "wb") as f:
        pickle.dump(bm25, f)
    print(f"BM25 index saved: {BM25_INDEX_PATH}")

    # --- Metadata ---
    with open(METADATA_PATH, "w", encoding="utf-8") as f:
        json.dump(all_chunks, f, indent=2, ensure_ascii=False)
    print(f"Metadata saved: {METADATA_PATH}")


def main():
    print("=" * 60)
    print("ACRAGE Ingest Pipeline")
    print("=" * 60)
    print(f"\nKnowledge base: {KNOWLEDGE_BASE_DIR}")
    print("\nLoading documents...")
    documents = load_documents()
    print(f"\nLoaded {len(documents)} documents.")
    build_indices(documents)
    print("\nIngestion complete. You can now run: python main.py")


if __name__ == "__main__":
    main()
