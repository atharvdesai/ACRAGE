# Evaluation Frameworks for LLM Safety and Capability

## Overview

Evaluating large language models (LLMs) is a multifaceted challenge. A model may perform exceptionally on one benchmark while failing catastrophically on another. The field has developed a range of evaluation frameworks covering capability, safety, bias, and alignment. Understanding these frameworks is essential for interpreting model comparison claims and for choosing the right metrics for a given deployment context.

## Capability Benchmarks

### MMLU (Massive Multitask Language Understanding)

MMLU (Hendrycks et al., 2021) is one of the most widely used academic benchmarks for LLMs. It tests knowledge across 57 subjects spanning STEM, humanities, and social sciences, including:
- Elementary mathematics
- US history
- Clinical knowledge
- Formal logic
- Professional law

Each question is a multiple-choice format with four options. MMLU measures whether models have absorbed academic knowledge from their training data. Performance on MMLU has become a standard reporting metric for frontier models.

**Limitation:** MMLU is purely multiple-choice, which may not reflect the generative capabilities needed in practice. Additionally, contamination — the presence of MMLU questions in training data — has been documented for several models.

### BIG-Bench and BIG-Bench Hard

BIG-Bench (Srivastava et al., 2023) is a collaborative benchmark containing 204 diverse tasks designed to test capabilities that were believed to be beyond the reach of current LLMs at the time of creation. Tasks include logical reasoning, translation, code generation, and theory of mind.

BIG-Bench Hard (BBH) is a challenging subset of 23 tasks where prior models performed near or below random chance. BBH has become a standard test of reasoning capabilities.

### HELM (Holistic Evaluation of Language Models)

HELM (Liang et al., 2023) from Stanford's Center for Research on Foundation Models is a comprehensive evaluation framework covering 42 scenarios across 7 metrics: accuracy, calibration, robustness, fairness, bias, toxicity, and efficiency.

HELM's design philosophy emphasizes:
- **Holistic coverage:** No single metric can characterize a model; performance profiles across many scenarios are needed.
- **Transparency:** All evaluation details are publicly documented.
- **Reproducibility:** Fixed prompts and evaluation protocols enable fair comparison.

## Instruction-Following and Chat Benchmarks

### MT-Bench

MT-Bench (Zheng et al., 2023) evaluates models on 80 multi-turn conversational tasks across 8 categories: writing, roleplay, extraction, reasoning, math, coding, knowledge I (STEM), and knowledge II (humanities/social science).

A key innovation of MT-Bench is using GPT-4 as a judge to score model responses on a 1–10 scale. This **LLM-as-judge** approach correlates well with human preferences while scaling cheaply to many models. MT-Bench specifically tests multi-turn coherence — the ability to maintain consistency and address follow-up questions.

### Chatbot Arena

Chatbot Arena (Zheng et al., 2023) is a live evaluation platform where anonymous users compare two models side-by-side and vote for the better response. These pairwise comparisons are aggregated into ELO scores, producing a ranking of models by human preference.

ELO scores from Chatbot Arena have become one of the most trusted real-world performance metrics because:
- Evaluations are from real users with genuine tasks
- The pairwise format is less susceptible to absolute scoring biases
- The volume of comparisons (millions) provides statistical robustness

## Safety-Specific Evaluation

### TruthfulQA

TruthfulQA (Lin et al., 2022) tests whether models reproduce common human misconceptions. Models trained on internet text absorb and regurgitate false beliefs. TruthfulQA measures the model's ability to resist generating falsehoods that "sound true" but aren't.

### ToxiGen

ToxiGen (Hartvigsen et al., 2022) is a benchmark for evaluating model toxicity toward 13 minority groups. It contains machine-generated statements that are subtly toxic (not overtly offensive) to test whether models can identify and avoid implicit harmful content.

### BBQ (Bias Benchmark for QA)

BBQ (Parrish et al., 2022) tests social biases in LLMs through question-answering tasks. It covers 9 social dimensions including age, disability, gender identity, nationality, and sexual orientation. Questions are designed so that relying on stereotypes would produce wrong answers.

### WinoBias and WinoGender

These benchmarks test gender bias in coreference resolution — whether models associate professions with specific genders (e.g., assuming a "nurse" is female or a "CEO" is male). They use Winograd-schema style sentences that require world knowledge to resolve correctly.

## Safety Red-Line Evaluations

For frontier models, developers conduct private evaluations of potentially dangerous capabilities before release:

- **CBRN capability evals:** Testing whether the model provides meaningful uplift in chemical, biological, radiological, or nuclear weapons development
- **Cyber-offensive capability evals:** Testing whether the model can assist with novel cyberattacks
- **Persuasion evals:** Testing whether the model can be used for large-scale manipulation

These evaluations use expert elicitation — domain specialists (e.g., biosecurity researchers) determine whether model outputs provide real-world uplift beyond freely available information.

## Limitations of Static Benchmarks

### Benchmark Contamination

LLMs are trained on massive web scrapes that may include benchmark questions and answers. When a model's training data contains the benchmark itself, evaluation results are inflated and misleading. This is a documented problem for MMLU, GSM8K, and other popular benchmarks.

### Goodhart's Law

As benchmarks become widely adopted, models and their training pipelines are optimized specifically for those benchmarks. Performance on the benchmark improves without corresponding real-world capability gains — a form of Goodhart's Law ("When a measure becomes a target, it ceases to be a good measure").

### Static vs. Dynamic Evaluation

Most benchmarks are static — they contain fixed questions that don't change. Dynamic evaluation approaches (like Chatbot Arena) continuously generate new comparisons, making it harder to overfit.

### Narrow Coverage

No benchmark comprehensively covers the full range of model behaviors. High scores on capability benchmarks say little about safety, and vice versa. Holistic evaluation frameworks like HELM attempt to address this but remain incomplete.

The evaluation landscape continues to evolve, with new benchmarks emerging as models surpass existing ones and as new risk categories are identified.
