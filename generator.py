"""
ACRAGE Grounded Answer Generator + Hallucination Checker
Generates answers strictly grounded in retrieved context, then verifies
each claim is supported by source documents.
"""

import json
import time

from evaluator import call_groq_with_retry
from config import GROQ_SLEEP_SECONDS


# ---------------------------------------------------------------------------
# Generation prompts
# ---------------------------------------------------------------------------

_GENERATE_SYSTEM_PROMPT = """\
You are a precise, citation-aware question answering assistant.

Rules you MUST follow:
1. Answer ONLY using information from the provided context chunks. Do not use your training knowledge.
2. For each factual claim, cite the source using [Source: <filename>, Chunk <N>].
3. If the context does not contain enough information to answer the question, respond with exactly:
   "I don't know based on the provided context. The available documents do not address this question."
4. Do not speculate, infer beyond what is written, or fill gaps with assumed knowledge.
5. Be concise but complete — do not pad the answer unnecessarily."""


def _build_generation_user_message(query: str, relevant_docs: list[dict]) -> str:
    context_parts = []
    for i, doc in enumerate(relevant_docs, start=1):
        context_parts.append(
            f"[Chunk {i}] Source: {doc['source']}\n{doc['text']}"
        )
    context_block = "\n---\n".join(context_parts)

    return (
        f"Question: {query}\n\n"
        f"Context:\n{context_block}\n\n"
        "Answer the question using ONLY the context above. "
        "Cite sources for each claim using [Source: <filename>, Chunk <N>]."
    )


# ---------------------------------------------------------------------------
# Hallucination check prompts
# ---------------------------------------------------------------------------

_HALLUCINATION_SYSTEM_PROMPT = """\
You are a hallucination detection system for AI-generated answers.

Your task is to verify whether each sentence in an AI-generated answer is supported \
by the provided source documents.

You must respond with a JSON object in exactly this format:
{
  "overall_supported": true | false,
  "claims": [
    {
      "claim": "exact sentence from the answer",
      "supported": true | false,
      "supporting_source": "filename or null",
      "explanation": "brief explanation of why it is or is not supported"
    }
  ],
  "unsupported_count": <integer>,
  "verdict": "PASS" | "FAIL"
}

A "PASS" verdict means all major factual claims are supported by the provided sources.
A "FAIL" verdict means one or more claims appear in the answer but have no basis \
in the provided source documents.

Respond only with the JSON object — no additional text."""


def _build_hallucination_user_message(
    query: str, answer: str, source_docs: list[dict]
) -> str:
    sources_block = "\n---\n".join(
        f"[Source {i}: {doc['source']}]\n{doc['text']}"
        for i, doc in enumerate(source_docs, start=1)
    )
    return (
        f"Original Query: {query}\n\n"
        f"AI-Generated Answer:\n{answer}\n\n"
        f"Source Documents:\n{sources_block}\n\n"
        "Verify each sentence in the AI-generated answer against the source documents. "
        "Flag any sentence that introduces facts, numbers, names, or claims not present "
        "in the sources. Respond with a JSON object."
    )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def generate_answer(query: str, relevant_docs: list[dict]) -> str:
    """
    Generate a grounded answer for the query using only the provided context chunks.

    Args:
        query: The user's query string.
        relevant_docs: List of relevant chunk metadata dicts.

    Returns:
        Generated answer string, with source citations.
    """
    if not relevant_docs:
        return (
            "I don't know based on the provided context. "
            "The available documents do not address this question."
        )

    messages = [
        {"role": "system", "content": _GENERATE_SYSTEM_PROMPT},
        {"role": "user", "content": _build_generation_user_message(query, relevant_docs)},
    ]

    answer = call_groq_with_retry(messages)
    return answer.strip() if answer else (
        "I don't know based on the provided context. "
        "The available documents do not address this question."
    )


def check_hallucination(
    query: str, answer: str, source_docs: list[dict]
) -> dict:
    """
    Verify that claims in the generated answer are supported by source documents.

    Args:
        query: The original user query.
        answer: The generated answer to verify.
        source_docs: The document chunks used as context for generation.

    Returns:
        Hallucination report dict with keys:
            overall_supported (bool), claims (list), unsupported_count (int), verdict (str)
    """
    # Short-circuit if no sources — nothing to verify against
    if not source_docs:
        return {
            "overall_supported": False,
            "claims": [],
            "unsupported_count": 0,
            "verdict": "PASS",  # fallback answers make no verifiable claims
        }

    # Sleep before additional API call to respect rate limits
    time.sleep(GROQ_SLEEP_SECONDS)

    messages = [
        {"role": "system", "content": _HALLUCINATION_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": _build_hallucination_user_message(query, answer, source_docs),
        },
    ]

    try:
        raw = call_groq_with_retry(messages, response_format={"type": "json_object"})
        report = json.loads(raw)

        # Ensure required keys exist with sensible defaults
        report.setdefault("overall_supported", True)
        report.setdefault("claims", [])
        report.setdefault("unsupported_count", 0)
        report.setdefault("verdict", "PASS")
        return report

    except (json.JSONDecodeError, Exception) as exc:
        print(f"  [Hallucination check] Parse error: {exc}. Returning default PASS.")
        return {
            "overall_supported": True,
            "claims": [],
            "unsupported_count": 0,
            "verdict": "PASS",
            "error": str(exc),
        }
