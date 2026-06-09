"""
ACRAGE LangGraph Workflow
Defines the stateful corrective RAG pipeline using a LangGraph StateGraph.

Pipeline:
  START → retrieve → evaluate → [conditional routing]
                                    ├─ generate → hallucination_check → END
                                    ├─ rewrite  → retrieve (loop, max 2)
                                    └─ fallback → END
"""

import time
from typing import Annotated, Optional
import operator

from langgraph.graph import END, START, StateGraph
from typing_extensions import TypedDict

from config import MAX_REWRITE_ATTEMPTS, RELEVANCE_THRESHOLD, GROQ_SLEEP_SECONDS
from evaluator import call_groq_with_retry, evaluate_relevance
from generator import check_hallucination, generate_answer
from retriever import retrieve_hybrid


# ---------------------------------------------------------------------------
# State Definition
# ---------------------------------------------------------------------------

class ACRAGEState(TypedDict):
    # Core fields — overwrite semantics (plain TypedDict field, no reducer)
    query: str                          # current query (may be rewritten)
    rewrite_count: int                  # number of corrective rewrites so far
    answer: Optional[str]               # final generated answer
    hallucination_report: Optional[dict]

    # Plain overwrite (NOT operator.add) — avoids accumulation bug in the rewrite loop
    documents: list       # retrieved chunks for the current retrieval cycle
    evaluations: list     # (doc, score, reason) tuples for current cycle

    # Append semantics — accumulates across all nodes for the audit trail
    nodes_visited: Annotated[list, operator.add]


# ---------------------------------------------------------------------------
# Node: retrieve
# ---------------------------------------------------------------------------

def retrieve(state: ACRAGEState) -> dict:
    """Hybrid retrieval for the current query."""
    query = state["query"]
    docs = retrieve_hybrid(query)
    return {
        "documents": docs,          # overwrites previous documents
        "nodes_visited": ["retrieve"],
    }


# ---------------------------------------------------------------------------
# Node: evaluate
# ---------------------------------------------------------------------------

def evaluate(state: ACRAGEState) -> dict:
    """LLM-as-judge relevance scoring for each retrieved chunk."""
    query = state["query"]
    documents = state["documents"]
    evals = evaluate_relevance(query, documents)
    return {
        "evaluations": evals,       # overwrites previous evaluations
        "nodes_visited": ["evaluate"],
    }


# ---------------------------------------------------------------------------
# Routing function (conditional edge — not a node)
# ---------------------------------------------------------------------------

def route_after_evaluate(state: ACRAGEState) -> str:
    """
    Determine next node based on relevance fraction and rewrite count.

    Returns one of: "generate", "rewrite", "fallback"
    """
    evaluations = state.get("evaluations", [])
    rewrite_count = state.get("rewrite_count", 0)

    if not evaluations:
        return "fallback"

    # Weighted relevance: relevant=1.0, ambiguous=0.5, irrelevant=0.0
    total = len(evaluations)
    weighted_sum = sum(score for _, score, _ in evaluations)
    relevant_fraction = weighted_sum / total

    if relevant_fraction >= RELEVANCE_THRESHOLD:
        return "generate"
    elif rewrite_count < MAX_REWRITE_ATTEMPTS:
        return "rewrite"
    else:
        return "fallback"


# ---------------------------------------------------------------------------
# Node: rewrite
# ---------------------------------------------------------------------------

_REWRITE_SYSTEM_PROMPT = """\
You are a query rewriting assistant for a retrieval-augmented generation system.

A user's query failed to retrieve sufficiently relevant documents from a knowledge \
base covering AI safety and alignment topics.

Rewrite the query to improve retrieval by:
- Using more specific or technical terminology
- Breaking compound questions into the most important sub-question
- Using alternative phrasings that cover the same concept

Return ONLY the rewritten query — no explanation, no preamble."""


def rewrite(state: ACRAGEState) -> dict:
    """Rewrite the query to improve retrieval quality."""
    query = state["query"]
    evaluations = state.get("evaluations", [])

    # Collect reasons why retrieval failed to inform the rewrite
    failure_reasons = [
        reason for _, score, reason in evaluations if score < 1.0
    ][:3]  # Limit to first 3 reasons to stay within TPM limits
    reasons_text = "\n".join(f"- {r}" for r in failure_reasons) if failure_reasons else "- No specific reasons."

    messages = [
        {"role": "system", "content": _REWRITE_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                f"Original query: {query}\n\n"
                f"Why retrieval failed:\n{reasons_text}\n\n"
                "Rewritten query:"
            ),
        },
    ]

    time.sleep(GROQ_SLEEP_SECONDS)  # Rate limiting
    new_query = call_groq_with_retry(messages).strip()
    if not new_query:
        new_query = query  # Fallback: keep original if rewrite fails

    return {
        "query": new_query,
        "rewrite_count": state.get("rewrite_count", 0) + 1,
        "nodes_visited": [f"rewrite(→ '{new_query[:60]}...')"] if len(new_query) > 60 else [f"rewrite(→ '{new_query}')"],
    }


# ---------------------------------------------------------------------------
# Node: generate
# ---------------------------------------------------------------------------

def generate(state: ACRAGEState) -> dict:
    """Generate a grounded answer from relevant document chunks."""
    query = state["query"]
    evaluations = state.get("evaluations", [])

    # Include relevant and ambiguous docs as context
    relevant_docs = [doc for doc, score, _ in evaluations if score >= 0.5]

    answer = generate_answer(query, relevant_docs)
    return {
        "answer": answer,
        "nodes_visited": ["generate"],
    }


# ---------------------------------------------------------------------------
# Node: hallucination_check
# ---------------------------------------------------------------------------

def hallucination_check(state: ACRAGEState) -> dict:
    """Verify the generated answer against source documents."""
    query = state["query"]
    answer = state.get("answer", "")
    evaluations = state.get("evaluations", [])

    relevant_docs = [doc for doc, score, _ in evaluations if score >= 0.5]
    report = check_hallucination(query, answer, relevant_docs)

    return {
        "hallucination_report": report,
        "nodes_visited": ["hallucination_check"],
    }


# ---------------------------------------------------------------------------
# Node: fallback
# ---------------------------------------------------------------------------

def fallback(state: ACRAGEState) -> dict:
    """Return a graceful fallback when retrieval consistently fails."""
    query = state["query"]
    rewrite_count = state.get("rewrite_count", 0)

    rewrite_info = (
        f" The query was rewritten {rewrite_count} time(s) without improvement."
        if rewrite_count > 0
        else ""
    )

    answer = (
        f"I was unable to find sufficient relevant information to answer: '{query}'.\n"
        f"The knowledge base may not contain information on this topic.{rewrite_info}"
    )

    return {
        "answer": answer,
        "hallucination_report": {
            "overall_supported": True,
            "claims": [],
            "unsupported_count": 0,
            "verdict": "PASS",  # Fallback makes no factual claims
        },
        "nodes_visited": ["fallback"],
    }


# ---------------------------------------------------------------------------
# Graph Assembly
# ---------------------------------------------------------------------------

def _build_graph():
    builder = StateGraph(ACRAGEState)

    # Register nodes
    builder.add_node("retrieve", retrieve)
    builder.add_node("evaluate", evaluate)
    builder.add_node("rewrite", rewrite)
    builder.add_node("generate", generate)
    builder.add_node("hallucination_check", hallucination_check)
    builder.add_node("fallback", fallback)

    # Entry point
    builder.add_edge(START, "retrieve")

    # retrieve → evaluate (always)
    builder.add_edge("retrieve", "evaluate")

    # evaluate → [generate | rewrite | fallback] (conditional)
    builder.add_conditional_edges(
        "evaluate",
        route_after_evaluate,
        {
            "generate": "generate",
            "rewrite": "rewrite",
            "fallback": "fallback",
        },
    )

    # rewrite → retrieve (corrective loop, capped by rewrite_count)
    builder.add_edge("rewrite", "retrieve")

    # generate → hallucination_check → END
    builder.add_edge("generate", "hallucination_check")
    builder.add_edge("hallucination_check", END)

    # fallback → END
    builder.add_edge("fallback", END)

    return builder.compile()


# Compiled graph singleton
_graph = None


def run_acrage(query: str) -> dict:
    """
    Run the full ACRAGE corrective RAG pipeline for a user query.

    Args:
        query: Natural language question.

    Returns:
        Final state dict containing:
            - query (str): Final query (may differ from input if rewritten)
            - answer (str): Generated answer or fallback message
            - documents (list): Retrieved chunks from last retrieval cycle
            - evaluations (list): (doc, score, reason) tuples
            - hallucination_report (dict): Claim-level hallucination analysis
            - nodes_visited (list): Audit trail of nodes traversed
            - rewrite_count (int): Number of corrective rewrites performed
    """
    global _graph
    if _graph is None:
        _graph = _build_graph()

    initial_state: ACRAGEState = {
        "query": query,
        "rewrite_count": 0,
        "answer": None,
        "hallucination_report": None,
        "documents": [],
        "evaluations": [],
        "nodes_visited": [],
    }

    final_state = _graph.invoke(initial_state)
    return final_state
