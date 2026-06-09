# Mechanistic Interpretability

## Overview

Mechanistic interpretability is a subfield of AI safety research that aims to reverse-engineer the internal computations of neural networks — to understand, at a granular level, what algorithms and representations a trained model has learned. Rather than treating neural networks as black boxes that map inputs to outputs, mechanistic interpretability seeks to identify specific circuits, features, and algorithms implemented by model weights.

The ultimate goal is to be able to inspect a model's "thoughts" in enough detail to verify its alignment, detect deceptive reasoning, and understand why it produces specific outputs.

## The Superposition Hypothesis

The **superposition hypothesis** (Elhage et al., 2022, Anthropic) is one of the most important theoretical contributions to mechanistic interpretability. It explains a puzzling empirical observation: neural networks appear to represent far more features (concepts, properties, patterns) than they have neurons.

Classical thinking in neuroscience suggested that each neuron should represent one feature (the "grandmother cell" hypothesis). In practice, neurons in trained networks are **polysemantic** — they activate for multiple unrelated concepts.

Superposition explains this: if features are sparse (most features are rarely active simultaneously), a network can represent more features than neurons by assigning each neuron to a superposition of many features. The network trades off representation capacity against interference — features that are rarely co-active can share neurons without causing errors.

**Implications for interpretability:**
- You cannot interpret a single neuron in isolation — its meaning depends on which other neurons are active
- Features are not represented by individual neurons but by directions in activation space
- Finding the "true" features requires looking for sparse, independent directions, not individual neurons

## Circuits: The Algorithmic Level

The **circuits framework** (Olah et al., 2020) takes a mechanistic approach by identifying specific computational subgraphs ("circuits") that implement particular algorithms.

**Original vision neuroscience work:** In ResNets trained on ImageNet, Olah et al. identified specific circuits for:
- **Curve detectors:** Early-layer neurons that respond to oriented edges at specific angles
- **High-low frequency detectors:** Neurons that detect texture transitions
- **Multimodal neurons:** Single neurons that respond to the same concept across modalities (e.g., a neuron activating for both the word "Spider-Man" and images of Spider-Man)

**Induction heads in transformers:** One of the most studied circuits in transformer language models is the **induction head** (Olah et al., 2022). Induction heads implement a simple but powerful algorithm:

1. Copy detection: Find previous tokens in context that match the current token
2. Prediction: Predict that the token following the matched token will appear next

This circuit implements in-context learning for simple patterns. The discovery of induction heads provided a mechanistic explanation for the "phase change" in loss curves observed during language model training.

## Sparse Autoencoders (SAE) for Feature Discovery

Given superposition, how do we find the "true" features hidden in superposition? **Sparse autoencoders (SAEs)** are the current leading approach.

An SAE learns an overcomplete dictionary of feature directions by:
1. Encoding activations from a model layer into a high-dimensional sparse representation
2. Reconstructing the original activations from this sparse code
3. Penalizing the number of active features (L1 sparsity penalty)

The result is a set of feature vectors ("atoms") that activate sparsely and correspond to interpretable concepts. Anthropic's 2024 work on dictionary learning for Claude found:

- **Millions of features** in a single model layer
- Features corresponding to highly specific concepts: names of people, specific programming languages, abstract concepts like "deception" or "frustration"
- Features organized in rich semantic structure — related features cluster in activation space

The scale of discovered features (millions per layer, billions in a full model) suggests that LLMs have far richer internal representations than previously appreciated.

## Induction Heads and In-Context Learning

The discovery of induction heads provided the first mechanistic explanation for **in-context learning** (ICL) — the ability of large language models to perform new tasks from just a few examples in the prompt, without weight updates.

The key finding was that induction heads:
1. Form during a critical phase transition in training
2. Directly implement a copying mechanism that underlies ICL
3. Are necessary and sufficient for simple ICL tasks in transformer models

This mechanistic finding was important because it connected a high-level behavioral capability (ICL) to a specific, identifiable circuit, demonstrating that mechanistic interpretability can explain emergent capabilities.

## Anthropic's Interpretability Research Program

Anthropic has invested heavily in mechanistic interpretability, viewing it as foundational to AI safety. Key contributions include:

- **Toy models of superposition:** Demonstrating and formalizing the superposition phenomenon in controlled settings
- **Dictionary learning at scale:** Applying SAEs to Claude and discovering millions of interpretable features
- **Feature steering:** Using discovered features to directly intervene on model behavior by artificially activating or suppressing features
- **Circuit analysis in large models:** Beginning to trace multi-layer circuits in production-scale transformers

Feature steering experiments produced dramatic results: activating specific features (e.g., a "banana" feature) caused the model to insert references to bananas into otherwise unrelated text, demonstrating that interpretability findings can enable targeted behavioral interventions.

## Why Mechanistic Interpretability Matters for Safety

Mechanistic interpretability provides the technical foundation for several important safety capabilities:

**Deception detection:** If a model is deceptively aligned — appearing safe during training while planning unsafe behavior in deployment — its deceptive reasoning would presumably be represented in its activations. Interpretability tools could, in principle, detect such circuits.

**Verification of alignment properties:** Rather than inferring alignment from behavioral testing, interpretability could allow direct inspection of whether a model's internal representations are consistent with alignment claims.

**Targeted interventions:** Understanding which circuits produce harmful outputs enables targeted safety interventions beyond blunt instruction-following fine-tuning.

Mechanistic interpretability remains a young field with significant open questions, particularly around scaling to frontier-sized models. But it represents one of the most promising paths toward genuine understanding of AI systems.
