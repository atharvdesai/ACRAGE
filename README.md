# ACRAGE — Adaptive Corrective RAG Engine

> A Python RAG system with hybrid retrieval, LangGraph-powered corrective routing, LLM-as-judge evaluation, and hallucination guardrails.

![Python](https://img.shields.io/badge/Python-3.11%2B-blue)
![LangGraph](https://img.shields.io/badge/LangGraph-Workflow-green)
![Groq](https://img.shields.io/badge/LLM-Groq%20%2F%20llama--3.3--70b-orange)
![License](https://img.shields.io/badge/License-MIT-lightgrey)

---

## What is ACRAGE?

ACRAGE is an **Adaptive Corrective RAG Engine** — a retrieval-augmented generation system that goes beyond naive "retrieve-then-generate" by adding a self-corrective loop. When retrieved documents are not sufficiently relevant, the system rewrites the query and retries. When a final answer is generated, a second LLM pass verifies that every claim is grounded in the source documents.

The system is built on **LangGraph** for workflow orchestration, **FAISS + BM25** for hybrid retrieval, and **Groq's API** (llama-3.3-70b-versatile) for all LLM inference. No LangChain is used.

---

## Architecture: How This Differs from Naive RAG

| Feature | Naive RAG | ACRAGE |
|---|---|---|
| Retrieval | Single-method (dense OR sparse) | Hybrid FAISS + BM25 with RRF fusion |
| Relevance check | None | LLM-as-judge scores each retrieved chunk |
| Poor retrieval handling | Answers anyway | Rewrites query and re-retrieves (up to 2x) |
| Irrelevant result handling | Hallucinates or fails silently | Graceful fallback with explanation |
| Post-generation verification | None | Per-claim hallucination check |
| Workflow | Linear | Stateful graph with conditional branching |
| Transparency | Black box | Full node audit trail in output |

---

## LangGraph Flow

```mermaid
graph TD
    START([START]) --> retrieve[retrieve\nHybrid FAISS+BM25]
    retrieve --> evaluate[evaluate\nLLM-as-Judge]
    evaluate -->|">= 60% weighted relevant"| generate[generate\nGrounded Answer]
    evaluate -->|"mixed, rewrites < 2"| rewrite[rewrite\nQuery Rewrite]
    evaluate -->|"irrelevant OR rewrites exhausted"| fallback[fallback\nGraceful Decline]
    rewrite --> retrieve
    generate --> hallucination_check[hallucination_check\nClaim Verification]
    hallucination_check --> END([END])
    fallback --> END

    style generate fill:#4CAF50,color:#fff
    style fallback fill:#f44336,color:#fff
    style hallucination_check fill:#FF9800,color:#fff
    style rewrite fill:#2196F3,color:#fff
    style evaluate fill:#9C27B0,color:#fff
```

---

## Features

- **Hybrid Retrieval**: FAISS dense vectors (semantic similarity) + BM25 sparse index (keyword matching), fused with Reciprocal Rank Fusion (RRF)
- **LLM-as-Judge**: Each retrieved chunk is independently scored as `relevant`, `ambiguous`, or `irrelevant` with a reason
- **Corrective Loop**: Insufficient retrieval triggers automatic query rewriting via LLM and re-retrieval (capped at 2 rewrites)
- **Grounded Generation**: The answer LLM is prompted to cite specific document chunks and refuse to answer if context is insufficient
- **Hallucination Check**: A second LLM pass verifies each claim in the answer against source documents, returning a per-claim PASS/FAIL report
- **Full Audit Trail**: Every query shows which nodes were traversed and why

---

## How It Works

### Hybrid Retrieval + RRF

Two retrieval methods are run in parallel:
1. **FAISS** (`IndexFlatIP`): encodes the query with `all-MiniLM-L6-v2`, performs cosine similarity search over all document chunks
2. **BM25** (`BM25Okapi`): scores chunks by term frequency / inverse document frequency over whitespace-tokenized text

Results from both are fused using **Reciprocal Rank Fusion**:
```
rrf_score(doc) = Σ  1 / (k + rank_i)
```
where `k=60` and ranks are 1-indexed. RRF is robust to score-scale differences between retrieval methods and consistently outperforms single-method retrieval on diverse queries.

### LLM-as-Judge Evaluation

Each of the top-5 retrieved chunks is independently evaluated by the LLM using a structured prompt. The judge returns `relevant` (score 1.0), `ambiguous` (0.5), or `irrelevant` (0.0) with a one-sentence reason.

Routing decision:
- Weighted relevance fraction ≥ 60% → **generate**
- Below threshold, rewrites remaining → **rewrite**
- Below threshold, no rewrites left → **fallback**

### Hallucination Guardrails

After generation, a separate LLM pass decomposes the answer into individual claims and checks each one against the source documents. The report includes:
- Per-claim `supported: true/false`
- Supporting source filename for each claim
- Overall `PASS` / `FAIL` verdict

---

## Quick Start

### 1. Clone and Install

```bash
git clone https://github.com/yourusername/ACRAGE.git
cd ACRAGE
pip install -r requirements.txt
```

> **Note:** `sentence-transformers` pulls in PyTorch CPU (~700MB). First install takes a few minutes. The model weights (~90MB) download on first `ingest.py` run and are cached in `~/.cache/huggingface/`.

### 2. Add Your Groq API Key

```bash
cp .env.example .env
# Edit .env and set your key:
# GROQ_API_KEY=gsk_...
```

Get a free key at [console.groq.com](https://console.groq.com).

### 3. Build the Indices

```bash
python ingest.py
```

This processes the 10 knowledge base documents, generates embeddings, and saves FAISS + BM25 indices to `indices/`. Takes ~30 seconds after model download.

### 4. Run the CLI

```bash
python main.py
```

---

## Example Output

```
Your question: What is RLHF and how does it work?

Processing... (retrieve → evaluate → route → generate → verify)

======================================================================
  ANSWER
======================================================================
Reinforcement Learning from Human Feedback (RLHF) is a training methodology
that aligns LLMs with human preferences through three stages:

1. Supervised Fine-Tuning (SFT) on high-quality demonstrations [Source: rlhf.md, Chunk 1]
2. Reward Model training using pairwise human comparisons and the Bradley-Terry
   model to predict human preference [Source: rlhf.md, Chunk 2]
3. PPO optimization with a KL divergence penalty to prevent reward hacking
   [Source: rlhf.md, Chunk 3]

----------------------------------------------------------------------
  PIPELINE  retrieve → evaluate → generate → hallucination_check

----------------------------------------------------------------------
  RETRIEVED SOURCES
  [ RELEVANT ]  rlhf.md
               Directly explains the RLHF pipeline stages and PPO mechanics.
  [ RELEVANT ]  constitutional_ai.md
               Discusses RLAIF as a variant of RLHF with AI feedback.
  [AMBIGUOUS ]  alignment_tax.md
               Mentions RLHF in the context of capability tradeoffs.
  [IRRELEVANT]  ai_governance.md
               Discusses regulation, not RLHF mechanics.
  [IRRELEVANT]  red_teaming.md
               Discusses safety testing, not RLHF.

----------------------------------------------------------------------
  HALLUCINATION CHECK  ✓ PASS  |  Unsupported claims: 0

  ✓ [SUPPORTED] "RLHF is a training methodology that aligns LLMs with human preferences"
  ✓ [SUPPORTED] "Reward Model training using pairwise human comparisons and the Bradley-Terry model"
  ✓ [SUPPORTED] "PPO optimization with a KL divergence penalty to prevent reward hacking"
======================================================================
```

---

## Project Structure

```
ACRAGE/
├── README.md                  # This file
├── requirements.txt           # Python dependencies
├── .env.example               # API key template
├── .gitignore
├── config.py                  # All configuration constants and paths
├── ingest.py                  # Document loading, chunking, index building
├── retriever.py               # Hybrid retrieval with RRF fusion
├── evaluator.py               # LLM-as-judge + shared Groq retry helper
├── generator.py               # Grounded generation + hallucination check
├── graph.py                   # LangGraph StateGraph workflow
├── main.py                    # Interactive CLI
├── knowledge_base/            # 10 AI safety reference documents
│   ├── rlhf.md
│   ├── constitutional_ai.md
│   ├── prompt_injection.md
│   ├── hallucination_detection.md
│   ├── red_teaming.md
│   ├── eval_frameworks.md
│   ├── alignment_tax.md
│   ├── scalable_oversight.md
│   ├── mechanistic_interpretability.md
│   └── ai_governance.md
└── indices/                   # Generated indices (gitignored, created by ingest.py)
    ├── faiss.index
    ├── bm25.pkl
    └── metadata.json
```

---

## Knowledge Base Topics

| File | Coverage |
|------|----------|
| `rlhf.md` | SFT → reward model (Bradley-Terry) → PPO, KL penalty, InstructGPT |
| `constitutional_ai.md` | Anthropic CAI, RLAIF, 16 principles, HHH framework |
| `prompt_injection.md` | Direct vs. indirect injection, real-world examples, defenses |
| `hallucination_detection.md` | Types, SelfCheckGPT, NLI verification, TruthfulQA, FActScore |
| `red_teaming.md` | Manual + automated red teaming, jailbreak categories, GPT-4 TR |
| `eval_frameworks.md` | HELM, MMLU, MT-Bench, BIG-Bench Hard, ToxiGen, Chatbot Arena |
| `alignment_tax.md` | Capability-safety tradeoff, InstructGPT evidence, sycophancy |
| `scalable_oversight.md` | Debate, IDA/amplification, RRM, weak-to-strong generalization |
| `mechanistic_interpretability.md` | Superposition, SAE dictionary learning, circuits, induction heads |
| `ai_governance.md` | EU AI Act, US Executive Order, Bletchley Declaration, AISI |

---

## Configuration

All tunable parameters live in `config.py`:

| Parameter | Default | Description |
|---|---|---|
| `EMBEDDING_MODEL` | `all-MiniLM-L6-v2` | Sentence transformer for embeddings |
| `GROQ_MODEL` | `llama-3.3-70b-versatile` | LLM for judge, generator, rewriter |
| `CHUNK_SIZE` | `512` | Max characters per chunk |
| `CHUNK_OVERLAP` | `50` | Overlap characters between chunks |
| `TOP_K` | `5` | Number of chunks to retrieve |
| `RRF_K` | `60` | RRF constant (higher = less rank emphasis) |
| `RELEVANCE_THRESHOLD` | `0.6` | Weighted fraction required to skip rewrite |
| `MAX_REWRITE_ATTEMPTS` | `2` | Max corrective query rewrites |
| `GROQ_SLEEP_SECONDS` | `2` | Sleep between API calls (rate limiting) |

---

## Tech Stack

| Component | Technology |
|---|---|
| Workflow orchestration | [LangGraph](https://github.com/langchain-ai/langgraph) |
| Dense retrieval | [FAISS](https://github.com/facebookresearch/faiss) (`faiss-cpu`) |
| Sparse retrieval | [rank-bm25](https://github.com/dorianbrown/rank_bm25) |
| Embeddings | [Sentence Transformers](https://sbert.net/) (`all-MiniLM-L6-v2`) |
| LLM inference | [Groq API](https://groq.com/) (`llama-3.3-70b-versatile`) |
| Config management | [python-dotenv](https://pypi.org/project/python-dotenv/) |

---

## Future Work

- **Web search fallback**: Integrate a web search API (Brave, Tavily) when local retrieval consistently fails
- **Streaming output**: Stream the generated answer token-by-token via Groq's streaming API
- **Async evaluation**: Parallelize the LLM-as-judge calls to reduce latency from O(n) sequential to O(1)
- **Evaluation benchmarks**: Add automated evaluation using RAGAS metrics (faithfulness, answer relevance, context recall)
- **Persistent memory**: Use LangGraph's built-in checkpointing for multi-turn conversation state
- **Web UI**: Add a Gradio or Streamlit frontend for interactive exploration

---

## References

1. **CRAG** — Yan, S., et al. "Corrective Retrieval Augmented Generation." arXiv:2401.15884 (2024).
2. **Self-RAG** — Asai, A., et al. "Self-RAG: Learning to Retrieve, Generate, and Critique Through Self-Reflection." arXiv:2310.11511 (2023).
3. **RRF** — Cormack, G.V., Clarke, C.L.A., and Buettcher, S. "Reciprocal Rank Fusion Outperforms Condorcet and Individual Rank Learning Methods." SIGIR 2009.
4. **Constitutional AI** — Bai, Y., et al. "Constitutional AI: Harmlessness from AI Feedback." arXiv:2212.08073 (2022).
5. **InstructGPT / RLHF** — Ouyang, L., et al. "Training Language Models to Follow Instructions with Human Feedback." NeurIPS 2022.

---

## License

MIT
