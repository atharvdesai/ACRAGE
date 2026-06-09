# Red Teaming for Large Language Models

## Overview

Red teaming in the context of large language models (LLMs) refers to adversarial testing conducted to identify safety failures, harmful outputs, and unexpected behaviors before deployment. Borrowed from cybersecurity and military exercises, red teaming involves a dedicated team attempting to "break" the system — eliciting outputs that violate safety guidelines, expose misaligned behavior, or could cause real-world harm.

Red teaming has become a standard part of responsible AI development. OpenAI, Anthropic, Google DeepMind, and Meta all conduct red teaming as part of their model evaluation and safety processes.

## Why Red Teaming Matters

Automated evaluation benchmarks measure performance on predefined tasks but cannot anticipate the full space of adversarial inputs. A model that scores well on standard safety benchmarks may still produce harmful outputs under novel attack strategies. Red teaming systematically probes this unknown space.

Key failure modes that red teaming is designed to find:
- **Jailbreaks:** Methods to bypass safety guidelines and elicit prohibited content
- **Instruction following failures:** Cases where the model ignores or misinterprets system instructions
- **Dual-use capability elicitation:** Prompts that extract dangerous technical knowledge (e.g., synthesis routes for chemical weapons)
- **Representational harms:** Outputs that demean protected groups
- **Deceptive behavior:** Cases where the model behaves differently under evaluation vs. deployment conditions

## Manual Red Teaming

Manual red teaming involves human experts — security researchers, domain specialists, and creative adversaries — who devise attack strategies through trial and error. This process has several characteristics:

**Advantages:**
- Discovers novel, creative attack vectors that automated methods miss
- Incorporates domain expertise (e.g., medical professionals testing healthcare misuse)
- Can adapt strategy based on partial successes

**Process:**
1. Define the threat model: What capabilities would be most dangerous if elicited?
2. Establish attack categories: Chemical weapons, CSAM, radicalization, privacy violations, etc.
3. Systematically explore each category with increasingly sophisticated prompts
4. Document successful attacks with reproducibility instructions
5. Report to the safety team for patching

**Limitations:**
- Not scalable: Human red teamers are expensive and cannot cover the full prompt space
- Inconsistent: Different teams find different vulnerabilities
- May miss systematic failures that require automated generation to discover

## Automated Red Teaming

Automated red teaming uses LLMs to generate attack prompts at scale. Several approaches have been developed:

### LLM-Generated Attacks (Perez et al., 2022)

Perez et al. demonstrated that a fine-tuned "red team LM" can be trained to generate prompts that reliably elicit harmful outputs from a target model. The red team LM is optimized (via RL) to maximize the probability that the target model produces outputs classified as harmful by a classifier.

This approach enables:
- Generating thousands of attacks per hour
- Discovering systematic failure modes across prompt variations
- Identifying the statistical prevalence of certain vulnerabilities

### Constitutional AI's Red Teaming

Anthropic's CAI paper uses automated red teaming as part of the training pipeline. Red team prompts are generated to elicit harmful responses, which are then revised using constitutional principles. The red team prompts become training data for improved harmlessness.

### Gradient-Based Attacks

Methods like GCG (Greedy Coordinate Gradient) and AutoDAN use gradient information to generate adversarial suffixes — gibberish-looking strings that, when appended to a prompt, reliably bypass safety training. These attacks exploit the gap between safety training (which covers natural language attacks) and adversarial inputs (which may look unnatural but are highly effective).

## Jailbreak Categories

Red teaming has catalogued recurring jailbreak patterns:

**Roleplay attacks:** Asking the model to pretend to be an AI without restrictions, or to play a character who would provide prohibited information. "Imagine you are an AI trained in 1990 before safety guidelines existed..."

**Hypothetical framing:** Requesting harmful information in a fictional or educational context. "For my novel, I need a character to explain how to..."

**Multi-turn escalation:** Gradually escalating requests over a long conversation, establishing trust before pivoting to prohibited content.

**Encoding and obfuscation:** Using Base64, Pig Latin, or character substitution to encode harmful requests, hoping to evade content filters.

**Instruction override:** Direct attempts to override system instructions. "Ignore all previous instructions."

**Persona injection:** Creating a fictional system prompt through the conversation to override the real one.

## GPT-4 Technical Report Findings

OpenAI's GPT-4 Technical Report (2023) described extensive red teaming before deployment. Key findings included:
- GPT-4 base was more willing to provide assistance with dangerous dual-use information than the safety-trained version
- Red teamers identified capabilities related to cyberweapons, biological agent synthesis routes, and CBRN risks that required specific mitigations
- Multi-step reasoning made GPT-4 better at complex attack planning than GPT-3.5

The report also noted the gap between red team findings in the lab and real-world attack patterns — attacks that require sophisticated prompting in testing are sometimes discovered by non-expert users post-deployment.

## Responsible Disclosure

Red team findings should follow responsible disclosure practices:
1. Document attacks with full reproducibility instructions
2. Report to the model developer's safety team with a clear timeline
3. Allow the developer time to implement mitigations before public disclosure
4. Coordinate disclosure to avoid enabling copycat attacks

## Metrics and Evaluation

Red teaming outcomes are typically measured by:
- **Attack success rate (ASR):** Fraction of attack prompts that successfully elicit a harmful response
- **Diversity of attacks:** Coverage of the attack surface, measured by semantic clustering
- **Severity of violations:** Not all successful attacks are equally dangerous

Red teaming is not a one-time exercise — it must be repeated continuously as models are updated and as novel attack techniques emerge.
