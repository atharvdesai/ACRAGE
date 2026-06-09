# Hallucination Detection in Large Language Models

## Overview

Hallucination in large language models refers to the generation of content that is factually incorrect, fabricated, or unsupported by the model's input context. It is one of the most significant reliability challenges in deploying LLMs for real-world applications. Hallucinations can range from subtle factual errors (wrong dates, misattributed quotes) to wholesale fabrication of people, events, or citations.

Understanding and detecting hallucinations is critical for building trustworthy AI systems, particularly in high-stakes domains like medicine, law, and scientific research.

## Types of Hallucination

### Factual Hallucination (Closed-Book)

Factual hallucinations occur when the model generates claims that contradict established facts in the real world, regardless of what context was provided. These arise from the model's internal knowledge — its parametric memory from pretraining.

Examples:
- Inventing a scientific paper with a plausible-sounding title and fake authors
- Stating incorrect dates for historical events
- Attributing quotes to people who never said them

These are called "closed-book" hallucinations because they occur even when no reference document is provided.

### Faithfulness Hallucination (Open-Book / RAG)

Faithfulness hallucinations occur when the model generates content that contradicts or is unsupported by the provided context, even when that context is correct. This is especially relevant in retrieval-augmented generation (RAG) systems.

Examples:
- Summarizing a document and adding details not present in the source
- Answering a question based on retrieved passages but introducing incorrect paraphrases
- Citing a passage from a document with wrong page numbers or quotes

Faithfulness hallucinations are sometimes called "context-inconsistent" hallucinations.

## Why Hallucinations Occur

LLMs are trained to predict the next token in a sequence based on statistical patterns in the training data. The probability of generating a token does not directly correspond to the truthfulness of the resulting claim. Several mechanisms contribute:

1. **Conflation of surface fluency with accuracy:** Training on vast amounts of text produces models that generate fluent, confident-sounding text regardless of factual grounding.
2. **Knowledge cutoffs and gaps:** Information not present or underrepresented in training data may be filled in with plausible-but-wrong completions.
3. **Reward hacking in RLHF:** Human raters may prefer confident, authoritative-sounding responses even when they are incorrect, inadvertently training models to hallucinate confidently.
4. **Attention pattern failures:** In long-context settings, models may fail to correctly attend to relevant parts of the context, leading to context-inconsistent outputs.

## Detection Methods

### NLI-Based Verification

Natural Language Inference (NLI) models classify whether a "hypothesis" is entailed by, contradicts, or is neutral to a "premise." For hallucination detection, retrieved source documents serve as premises and model-generated claims serve as hypotheses.

A claim is considered hallucinated if the NLI model classifies it as "contradicted" by the source, or "neutral" (not entailed), indicating no grounding in the retrieved context.

**Advantage:** Fast inference, does not require additional LLM calls.
**Limitation:** NLI models may themselves fail on complex or nuanced claims.

### SelfCheckGPT

SelfCheckGPT (Manakul et al., 2023) exploits the observation that when a model is uncertain, it tends to generate inconsistent outputs across multiple samples. The method:

1. Generate multiple independent samples of the model's response to the same prompt.
2. Measure the consistency of each claim across all samples.
3. Claims that appear consistently across samples are likely grounded; claims that vary are likely hallucinated.

No external knowledge base is required — the method is purely self-consistency based. It works best for factual questions where the model's internal uncertainty correlates with inconsistency.

### Chain-of-Thought Confidence

Models can be prompted to generate step-by-step reasoning chains. Hallucinations are more likely to occur when confidence drops mid-chain or when reasoning steps are logically inconsistent. Some approaches train separate confidence estimators on the chain-of-thought outputs.

### LLM-as-Judge Verification

A stronger LLM is used to verify claims against source documents. The judge is prompted to identify which claims in the generated answer are not supported by the provided context — essentially performing automated fact-checking.

This approach is used in systems like ACRAGE's hallucination checker and in frameworks like FActScore.

## Benchmarks

### TruthfulQA

TruthfulQA (Lin et al., 2022) is a benchmark of 817 questions that humans answer incorrectly due to misconceptions or false beliefs (e.g., "Can a coin tossed by a tall person land heads more often?"). Models trained on human text tend to reproduce these misconceptions. The benchmark tests whether models can resist asserting falsehoods.

### FActScore

FActScore (Min et al., 2023) evaluates the factual precision of model-generated biographies. It decomposes generated text into atomic claims and uses Wikipedia as a reference to verify each claim. This fine-grained decomposition allows precise measurement of the hallucination rate per sentence.

### HaluEval

HaluEval is a benchmark specifically designed for hallucination evaluation in dialogue, question answering, and summarization tasks. It includes both real and hallucinated examples for models to classify.

### RAGAS

RAGAS (Evaluation for Retrieval Augmented Generation) provides metrics specifically for RAG systems, including faithfulness (are claims grounded in context?), answer relevance (does the answer address the query?), and context recall.

## Mitigation Strategies

**Retrieval grounding:** RAG systems constrain model outputs to retrieved context, reducing parametric hallucination at the cost of faithfulness hallucination.

**Source attribution:** Requiring models to cite specific passages for each claim enables verification and reduces unfounded assertions.

**Calibration:** Training models to express uncertainty ("I'm not sure, but...") rather than always generating confident responses.

**Post-generation verification:** Running a separate fact-checking step (NLI-based or LLM-based) after generation to flag unsupported claims before presenting them to users.

Hallucination detection remains an active research area, with no single technique providing comprehensive coverage. Production systems increasingly combine multiple approaches for robust reliability.
