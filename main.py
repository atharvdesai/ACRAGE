"""
ACRAGE — Adaptive Corrective RAG Engine
Interactive CLI entry point.

Usage:
    python main.py

Prerequisites:
    1. pip install -r requirements.txt
    2. Copy .env.example to .env and set GROQ_API_KEY
    3. python ingest.py   (build FAISS + BM25 indices from knowledge base)
"""

from graph import run_acrage

DIVIDER_WIDE = "=" * 70
DIVIDER_THIN = "-" * 70


def _verdict_badge(verdict: str) -> str:
    return "✓ PASS" if verdict == "PASS" else "✗ FAIL"


def _relevance_label(score: float) -> str:
    if score == 1.0:
        return "RELEVANT"
    elif score == 0.5:
        return "AMBIGUOUS"
    return "IRRELEVANT"


def pretty_print_result(result: dict) -> None:
    print()
    # ── Answer ──────────────────────────────────────────────────────────────
    print(DIVIDER_WIDE)
    print("  ANSWER")
    print(DIVIDER_WIDE)
    answer = result.get("answer") or "No answer generated."
    print(answer)

    # ── Nodes Traversed ─────────────────────────────────────────────────────
    print()
    print(DIVIDER_THIN)
    nodes = result.get("nodes_visited", [])
    pipeline = " → ".join(nodes) if nodes else "none"
    print(f"  PIPELINE  {pipeline}")

    rewrite_count = result.get("rewrite_count", 0)
    if rewrite_count > 0:
        original_query = result.get("_original_query", "")
        final_query = result.get("query", "")
        print(f"  REWRITES  {rewrite_count}x  |  Final query: \"{final_query}\"")

    # ── Sources ──────────────────────────────────────────────────────────────
    print()
    print(DIVIDER_THIN)
    print("  RETRIEVED SOURCES")
    evaluations = result.get("evaluations", [])
    if evaluations:
        for doc, score, reason in evaluations:
            label = _relevance_label(score)
            print(f"  [{label:^10}]  {doc['source']}")
            print(f"               {reason}")
    else:
        print("  No documents were evaluated.")

    # ── Hallucination Report ─────────────────────────────────────────────────
    print()
    print(DIVIDER_THIN)
    report = result.get("hallucination_report")
    if report:
        verdict = report.get("verdict", "UNKNOWN")
        unsupported = report.get("unsupported_count", 0)
        badge = _verdict_badge(verdict)
        print(f"  HALLUCINATION CHECK  {badge}  |  Unsupported claims: {unsupported}")
        claims = report.get("claims", [])
        if claims:
            print()
            for claim in claims:
                status = "SUPPORTED" if claim.get("supported") else "UNSUPPORTED"
                prefix = "  ✓" if claim.get("supported") else "  ✗"
                claim_text = claim.get("claim", "")
                # Truncate long claims for readability
                if len(claim_text) > 100:
                    claim_text = claim_text[:97] + "..."
                print(f'{prefix} [{status}] "{claim_text}"')
                if not claim.get("supported"):
                    explanation = claim.get("explanation", "")
                    print(f"              {explanation}")
    else:
        print("  HALLUCINATION CHECK  (not performed)")

    print()
    print(DIVIDER_WIDE)
    print()


def main() -> None:
    print()
    print(DIVIDER_WIDE)
    print("  ACRAGE — Adaptive Corrective RAG Engine")
    print("  Knowledge base: AI Safety & Alignment (10 documents)")
    print("  Model: llama-3.3-70b-versatile via Groq")
    print(DIVIDER_WIDE)
    print()
    print("  Note: Each query takes ~20-40s due to API rate limiting (30 RPM).")
    print("  Type 'exit' or 'quit' to stop. Press Ctrl+C to interrupt.")
    print()

    while True:
        try:
            query = input("Your question: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nExiting ACRAGE.")
            break

        if not query:
            continue
        if query.lower() in {"exit", "quit", "q"}:
            print("Goodbye.")
            break

        print(f"\nProcessing... (retrieve → evaluate → route → generate → verify)")
        print("This may take 20-40 seconds due to rate limiting.\n")

        try:
            result = run_acrage(query)
            pretty_print_result(result)
        except FileNotFoundError as exc:
            print(f"\nERROR: {exc}\n")
        except KeyboardInterrupt:
            print("\nQuery interrupted. Type 'exit' to quit or ask another question.\n")
        except Exception as exc:
            print(f"\nERROR during processing: {exc}")
            print("Check your GROQ_API_KEY and network connection.\n")


if __name__ == "__main__":
    main()
