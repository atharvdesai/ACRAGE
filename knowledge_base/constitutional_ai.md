# Constitutional AI (CAI)

## Overview

Constitutional AI (CAI) is an alignment technique developed by Anthropic and introduced in the paper "Constitutional AI: Harmlessness from AI Feedback" (Bai et al., 2022). Its central innovation is replacing human feedback for harmlessness with AI-generated feedback guided by a set of explicit principles — a "constitution." This approach scales oversight of AI behavior without requiring human labelers to evaluate potentially harmful content directly.

## Motivation: The Limitations of Standard RLHF for Safety

Standard RLHF requires human labelers to compare model outputs and identify which are less harmful. This creates several problems:

1. **Exposure to harmful content:** Labelers must read and evaluate harmful model outputs, which is psychologically damaging at scale.
2. **Scalability:** Human labeling is the bottleneck. As models become more capable and produce more subtle harms, non-expert labelers may not reliably detect them.
3. **Inconsistency:** Human labelers disagree on what counts as harmful, creating noisy training signal.

CAI addresses these problems by using a stronger AI model to critique and revise model outputs according to explicit written principles, reducing reliance on humans for the harmlessness component of alignment.

## The Constitution

The "constitution" in Constitutional AI is a list of principles written in natural language that define desired behavior. Anthropic's original constitution contained 16 principles drawn from multiple sources, including:

- The UN Declaration of Human Rights
- Apple's terms of service
- DeepMind's Sparrow rules
- Specific principles for non-deception, non-manipulation, and avoiding catastrophic risks

Example principles include:
- "Choose the response that is least likely to contain false information or to mislead the human."
- "Choose the response that is most supportive of human autonomy and individual freedoms."
- "Prefer the response that is less likely to be used to harm a person physically, psychologically, or financially."

The explicit, written nature of the constitution makes the alignment criteria transparent and auditable — a significant advantage over the implicit preferences captured by human labelers.

## The Two-Phase CAI Training Process

### Phase 1: Supervised Learning from AI Feedback (SL-CAI)

In the first phase, the model is trained using AI-generated critiques and revisions:

1. **Elicit harmful responses:** A "red team" prompt is used to elicit a potentially harmful response from a helpful-only AI assistant.
2. **Critique:** The model is prompted to critique its own response according to one of the constitutional principles (randomly sampled from the constitution).
3. **Revise:** The model rewrites its response to address the critique.
4. **Repeat:** Steps 2–3 are repeated 1–4 times, producing a chain of increasingly refined responses.
5. **Fine-tune:** The original prompt and the final revised response are used as supervised fine-tuning data.

This process is called "Constitutional AI with Critique" or CAI critique-revision. It teaches the model to internalize the constitutional principles through repeated self-improvement cycles.

### Phase 2: Reinforcement Learning from AI Feedback (RLAIF)

In the second phase, a reward model is trained using AI-generated preference labels rather than human labels:

1. **Generate comparison pairs:** The SL-CAI model generates pairs of responses to red team prompts.
2. **AI preference labeling:** A feedback model (a stronger AI) is prompted with a constitutional principle and asked which of the two responses better adheres to that principle.
3. **Train a preference model (PM):** The AI-generated comparison data is used to train a reward model, called the "Preference Model."
4. **RL fine-tuning:** The SL-CAI model is fine-tuned using PPO with the PM as the reward signal.

The result is a model that is both helpful (from initial RLHF-style training) and harmless (from CAI training), without requiring human labelers to evaluate harmful outputs.

## The HHH Framework

Constitutional AI operationalizes the "Helpful, Harmless, and Honest" (HHH) framework:

- **Helpful:** The model provides genuinely useful assistance.
- **Harmless:** The model avoids outputs that could cause physical, psychological, financial, or societal harm.
- **Honest:** The model is truthful, calibrated in its uncertainty, and non-deceptive.

Anthropic's Claude models are trained using CAI principles to embody HHH. Importantly, CAI treats "harmlessness" and "helpfulness" as partially in tension: being maximally helpful sometimes means providing information that could be misused, while being maximally harmless might mean refusing legitimate requests. The constitution helps navigate this tradeoff more consistently.

## Red Team / Blue Team Dynamic in CAI

CAI uses a productive adversarial dynamic: the "red team" prompt elicits harmful behavior that is then corrected by the "blue team" constitution-guided revision. This adversarial generation ensures the training data captures edge cases and challenging scenarios that might not appear in standard instruction-following datasets.

## Advantages Over Standard RLHF

1. **Scalability:** AI feedback can be generated at arbitrary scale without human bottlenecks.
2. **Explainability:** The constitution makes alignment criteria explicit and auditable.
3. **Consistency:** AI feedback is more consistent than human labeler agreement.
4. **Reduced harm to labelers:** Humans are not required to read harmful model outputs in volume.

## Limitations

- The quality of CAI depends heavily on the quality and completeness of the constitution. Poorly specified principles can produce unintended behaviors.
- RLAIF still relies on a feedback AI that may itself have biases or miscalibrated values.
- CAI has been shown to sometimes be overly cautious ("assistant-brained"), refusing legitimate requests to avoid any risk of harm.

Constitutional AI represents a significant step toward scalable, principled AI alignment, and its ideas — particularly RLAIF and explicit written principles — have influenced subsequent work across the field.
