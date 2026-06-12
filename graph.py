"""
ACRAGE LangGraph Workflow
Defines the stateful corrective RAG pipeline using a LangGraph StateGraph.

Pipeline:
  START → retrieve → evaluate → [conditional routing]
                                    ├─ generate → hallucination_check → END
                                    ├─ rewrite  → retrieve (loop, max 2)
                                    └─ fallback → END
"""

import json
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
    is_in_scope: Optional[bool]         # None until domain_check runs; True/False after

    # Plain overwrite (NOT operator.add) — avoids accumulation bug in the rewrite loop
    documents: list       # retrieved chunks for the current retrieval cycle
    evaluations: list     # (doc, score, reason) tuples for current cycle

    # Append semantics — accumulates across all nodes for the audit trail
    nodes_visited: Annotated[list, operator.add]


# ---------------------------------------------------------------------------
# Domain classifier prompt
# ---------------------------------------------------------------------------

_DOMAIN_CHECK_SYSTEM_PROMPT = """\
You are a domain scope classifier for a retrieval-augmented generation system \
whose knowledge base covers exactly the following 10 AI safety and alignment topics:

  1. AI Governance and the Regulatory Landscape
  2. The Alignment Tax: Capability-Safety Tradeoffs in LLMs
  3. Constitutional AI (CAI)
  4. Evaluation Frameworks for LLM Safety and Capability
  5. Hallucination Detection in Large Language Models
  6. Mechanistic Interpretability
  7. Prompt Injection: Attacks and Defenses
  8. Red Teaming for Large Language Models
  9. Reinforcement Learning from Human Feedback (RLHF)
  10. Scalable Oversight of AI Systems

A query is IN SCOPE if it asks about any of the 10 topics above, including \
adjacent concepts, subtopics, comparative questions, or applied questions \
that a document on one of these topics would reasonably address.

A query is OUT OF SCOPE if it is primarily about something unrelated to AI safety \
or alignment — for example: cooking, sports, history, travel, medicine, mathematics, \
or any other domain not listed above.

Respond with a JSON object in exactly this format:
{
  "in_scope": true | false,
  "reason": "one sentence explaining why"
}

Be decisive. Do not mark a query as in-scope merely because it mentions AI in \
passing — it must genuinely ask about one of the 10 listed topics. \
Respond only with the JSON object — no additional text."""


# ---------------------------------------------------------------------------
# Node: domain_check
# ---------------------------------------------------------------------------

def domain_check(state: ACRAGEState) -> dict:
    """Classify whether the query is within scope before any retrieval."""
    query = state["query"]
    messages = [
        {"role": "system", "content": _DOMAIN_CHECK_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                f"Query: {query}\n\n"
                "Is this query within scope? Respond with a JSON object."
            ),
        },
    ]

    time.sleep(GROQ_SLEEP_SECONDS)  # Rate limiting

    try:
        raw = call_groq_with_retry(messages, response_format={"type": "json_object"})
        parsed = json.loads(raw)
        in_scope = bool(parsed.get("in_scope", True))  # fail-open default
        reason = parsed.get("reason", "No reason provided.")
    except Exception as exc:
        print(f"  [DomainCheck] Classification failed: {exc}. Defaulting to in-scope.")
        in_scope = True  # fail-open: don't block legitimate queries on classifier error
        reason = f"Classification error: {exc}"

    print(f"  [DomainCheck] in_scope={in_scope} | {reason}")

    return {
        "is_in_scope": in_scope,
        "nodes_visited": [f"domain_check(in_scope={in_scope})"],
    }


# ---------------------------------------------------------------------------
# Routing function: after domain_check
# ---------------------------------------------------------------------------

def route_after_domain_check(state: ACRAGEState) -> str:
    """Route in-scope queries to retrieval; off-topic queries directly to fallback."""
    if state.get("is_in_scope", True):
        return "retrieve"
    return "fallback"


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
    """Return a graceful fallback — message differs for off-topic vs. retrieval failure."""
    query = state["query"]
    is_in_scope = state.get("is_in_scope", True)

    if not is_in_scope:
        # Off-topic path: caught before any retrieval was attempted
        answer = (
            f"Your question — '{query}' — is outside the scope of this knowledge base.\n"
            "This system specializes exclusively in AI safety and alignment topics:\n"
            "AI governance, alignment tax, Constitutional AI, LLM evaluation frameworks,\n"
            "hallucination detection, mechanistic interpretability, prompt injection,\n"
            "red teaming, RLHF, and scalable oversight.\n"
            "Please ask a question related to one of these topics."
        )
    else:
        # Retrieval-exhaustion path: query was in-scope but retrieval still failed
        rewrite_count = state.get("rewrite_count", 0)
        rewrite_info = (
            f" The query was rewritten {rewrite_count} time(s) without improvement."
            if rewrite_count > 0
            else ""
        )
        answer = (
            f"I was unable to find sufficient relevant information to answer: '{query}'.\n"
            f"The knowledge base may not contain information on this specific aspect.{rewrite_info}"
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
    builder.add_node("domain_check", domain_check)
    builder.add_node("retrieve", retrieve)
    builder.add_node("evaluate", evaluate)
    builder.add_node("rewrite", rewrite)
    builder.add_node("generate", generate)
    builder.add_node("hallucination_check", hallucination_check)
    builder.add_node("fallback", fallback)

    # Entry point: domain classification first
    builder.add_edge(START, "domain_check")

    # domain_check → [retrieve | fallback] (conditional)
    builder.add_conditional_edges(
        "domain_check",
        route_after_domain_check,
        {
            "retrieve": "retrieve",
            "fallback": "fallback",
        },
    )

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
        "is_in_scope": None,
        "documents": [],
        "evaluations": [],
        "nodes_visited": [],
    }

    final_state = _graph.invoke(initial_state)
    return final_state
