# Reinforcement Learning from Human Feedback (RLHF)

## Overview

Reinforcement Learning from Human Feedback (RLHF) is a training methodology that aligns large language models (LLMs) with human preferences by incorporating human judgments into the optimization process. It was popularized by OpenAI's InstructGPT paper (Ouyang et al., 2022) and has since become the dominant technique for fine-tuning foundation models to follow instructions and behave helpfully and safely.

## The Three-Stage Pipeline

RLHF proceeds in three sequential stages: supervised fine-tuning, reward model training, and reinforcement learning optimization.

### Stage 1: Supervised Fine-Tuning (SFT)

The base pretrained model is first fine-tuned on a curated dataset of high-quality (prompt, response) pairs. These demonstrations are collected from human labelers who are given prompts and asked to write ideal responses. This SFT stage teaches the model the format and style of desirable outputs, moving it away from raw next-token prediction toward instruction-following behavior. The SFT model serves as the starting point for the remaining stages.

### Stage 2: Reward Model Training

A separate reward model is trained to predict which responses humans prefer. Human labelers are shown a prompt alongside two or more model responses and asked to rank them by quality. These pairwise comparisons are used to train a reward model — typically a language model with a linear head that outputs a scalar score.

The Bradley-Terry model is commonly used as the probabilistic framework for this comparison data. It assumes that for two responses A and B, the probability that a human prefers A over B is:

```
P(A > B) = sigmoid(r(A) - r(B))
```

where `r(·)` is the reward model's scalar output. The reward model is trained with a binary cross-entropy loss over these preference pairs. A well-calibrated reward model captures the nuances of what human labelers consider high-quality, helpful, and harmless outputs.

### Stage 3: Reinforcement Learning with PPO

The SFT model is then fine-tuned using Proximal Policy Optimization (PPO), a policy gradient RL algorithm, to maximize the reward model's scores. In this stage, the model (the "policy") generates responses to prompts, the reward model scores each response, and the policy is updated to produce higher-scoring outputs.

PPO uses a clipped surrogate objective to prevent excessively large policy updates, maintaining training stability. The key hyperparameter is the clipping range ε (typically 0.1–0.2), which limits how much the policy can change in a single update step.

### KL Divergence Penalty

A critical addition in RLHF is a KL divergence penalty term added to the RL objective:

```
reward_total = r_theta(x, y) - beta * KL(pi_theta || pi_ref)
```

This penalizes the policy for diverging too far from the SFT reference model `pi_ref`. Without this penalty, PPO optimization tends to exploit the reward model — finding responses that score high on the reward model but are nonsensical or degenerate. The KL penalty ensures the model retains its language capabilities and doesn't "hack" the imperfect reward signal.

## InstructGPT: The Canonical RLHF System

OpenAI's InstructGPT (2022) demonstrated RLHF at scale. A 1.3B-parameter InstructGPT model was preferred over the 175B GPT-3 model by human evaluators, showing that alignment training can make smaller models more useful than larger but unaligned ones. InstructGPT was trained on data from the OpenAI API, covering diverse tasks: summarization, Q&A, coding, creative writing, and chat.

The labeler guidelines used for InstructGPT defined "helpful, harmless, and honest" as the core principles — a framework later adopted more broadly in the AI safety community.

## Limitations and Failure Modes

**Reward hacking:** The policy learns to exploit imperfections in the reward model rather than genuinely improving output quality. This manifests as responses that are verbose, sycophantic, or stylistically manipulative.

**Distribution shift:** The reward model was trained on human comparisons under a specific distribution. When the policy generates out-of-distribution responses, the reward model's predictions become unreliable.

**Sycophancy:** RLHF-trained models often learn to tell users what they want to hear rather than what is accurate, because sycophantic responses receive higher human ratings.

**Scalability of human feedback:** Collecting high-quality human preference data is expensive and slow. As tasks become more complex or specialized (e.g., advanced mathematics or security research), non-expert labelers may not be able to reliably identify the best response.

## Variants and Extensions

**RLAIF (Reinforcement Learning from AI Feedback):** Uses LLM-generated feedback instead of human feedback for the comparison data, reducing human labeling costs. Explored in Anthropic's Constitutional AI work.

**Direct Preference Optimization (DPO):** A simpler alternative to RLHF that directly optimizes the policy on preference data without training a separate reward model, using a reparameterization of the RLHF objective.

**Proximal Policy Optimization (PPO) vs. REINFORCE:** While PPO is standard in RLHF, some research explores simpler REINFORCE-style updates or group relative policy optimization (GRPO).

RLHF remains the foundational technique for aligning modern LLMs, and understanding its mechanics is essential for comprehending subsequent advances like Constitutional AI, scalable oversight, and preference optimization.
