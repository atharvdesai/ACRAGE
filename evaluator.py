"""
ACRAGE LLM-as-Judge Evaluator
Uses Groq LLM to score each retrieved document chunk for relevance to the query.
Also exposes the shared Groq retry helper imported by generator.py.
"""

import json
import time
from typing import Optional

from groq import APIConnectionError, APIError, Groq, RateLimitError

from config import (
    GROQ_API_KEY,
    GROQ_INITIAL_BACKOFF,
    GROQ_MAX_RETRIES,
    GROQ_MODEL,
    GROQ_SLEEP_SECONDS,
)

# Module-level Groq client (shared with generator.py via import)
if not GROQ_API_KEY:
    raise EnvironmentError(
        "GROQ_API_KEY not set. Copy .env.example to .env and add your Groq API key."
    )
_groq_client = Groq(api_key=GROQ_API_KEY)


# ---------------------------------------------------------------------------
# Shared Groq API helper with exponential backoff
# ---------------------------------------------------------------------------

def call_groq_with_retry(
    messages: list[dict],
    response_format: Optional[dict] = None,
    temperature: float = 0,
) -> str:
    """
    Call the Groq chat completions API with retry on transient errors.

    Args:
        messages: List of message dicts in OpenAI chat format.
        response_format: Optional dict, e.g. {"type": "json_object"}.
        temperature: Sampling temperature (default 0 for determinism).

    Returns:
        The raw string content of the first message choice.

    Raises:
        The last exception after exhausting all retries.
    """
    backoff = GROQ_INITIAL_BACKOFF

    for attempt in range(GROQ_MAX_RETRIES):
        try:
            kwargs: dict = {
                "model": GROQ_MODEL,
                "messages": messages,
                "temperature": temperature,
            }
            if response_format:
                kwargs["response_format"] = response_format

            response = _groq_client.chat.completions.create(**kwargs)
            return response.choices[0].message.content

        except RateLimitError:
            if attempt < GROQ_MAX_RETRIES - 1:
                print(f"  [Rate limit] Backing off {backoff}s (attempt {attempt + 1}/{GROQ_MAX_RETRIES})")
                time.sleep(backoff)
                backoff *= 2
            else:
                raise

        except (APIError, APIConnectionError) as exc:
            if attempt < GROQ_MAX_RETRIES - 1:
                print(f"  [API error: {exc}] Backing off {backoff}s (attempt {attempt + 1}/{GROQ_MAX_RETRIES})")
                time.sleep(backoff)
                backoff *= 2
            else:
                raise

    raise RuntimeError("Groq API call failed after all retries")


# ---------------------------------------------------------------------------
# Relevance scoring prompts
# ---------------------------------------------------------------------------

_EVAL_SYSTEM_PROMPT = """\
You are a document relevance classifier for a retrieval-augmented generation system.

Your task is to classify whether a retrieved document chunk is relevant to answering \
a user's query.

You must respond with a JSON object in exactly this format:
{
  "verdict": "relevant" | "ambiguous" | "irrelevant",
  "reason": "one sentence explanation of your reasoning"
}

Criteria:
- "relevant": The chunk directly addresses the query or contains facts needed to answer it.
- "ambiguous": The chunk is loosely related but unlikely to provide the best answer.
- "irrelevant": The chunk does not address the query at all.

Be strict. A chunk that merely mentions a keyword from the query but does not help answer \
it is "irrelevant". Respond only with the JSON object — no additional text."""


def _build_eval_user_message(query: str, document: dict) -> str:
    return (
        f"Query: {query}\n\n"
        f"Document chunk:\n---\n{document['text']}\n---\n"
        f"Source file: {document['source']}\n\n"
        "Classify this chunk's relevance to the query. Respond with a JSON object."
    )


_SCORE_MAP = {"relevant": 1.0, "ambiguous": 0.5, "irrelevant": 0.0}


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def evaluate_relevance(
    query: str, documents: list[dict]
) -> list[tuple[dict, float, str]]:
    """
    Evaluate each retrieved document chunk for relevance to the query.

    Args:
        query: The user's query string.
        documents: List of chunk metadata dicts from retrieve_hybrid().

    Returns:
        List of (document, score, reason) tuples where score is:
            1.0 = relevant, 0.5 = ambiguous, 0.0 = irrelevant
    """
    results = []

    for i, doc in enumerate(documents):
        messages = [
            {"role": "system", "content": _EVAL_SYSTEM_PROMPT},
            {"role": "user", "content": _build_eval_user_message(query, doc)},
        ]

        try:
            raw = call_groq_with_retry(
                messages,
                response_format={"type": "json_object"},
            )
            parsed = json.loads(raw)
            verdict = parsed.get("verdict", "irrelevant").lower().strip()
            reason = parsed.get("reason", "No reason provided.")
        except (json.JSONDecodeError, KeyError, Exception) as exc:
            print(f"  [Evaluator] Parse error for chunk {i}: {exc}. Marking irrelevant.")
            verdict = "irrelevant"
            reason = f"Evaluation failed: {exc}"

        score = _SCORE_MAP.get(verdict, 0.0)
        results.append((doc, score, reason))

        # Rate limiting: sleep between API calls (Groq free tier: 30 RPM)
        if i < len(documents) - 1:
            time.sleep(GROQ_SLEEP_SECONDS)

    return results
