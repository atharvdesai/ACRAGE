# AI Governance and the Regulatory Landscape

## Overview

AI governance refers to the policies, regulations, voluntary commitments, and institutional frameworks designed to ensure that AI systems are developed and deployed safely, ethically, and in the public interest. As frontier AI models demonstrate increasingly powerful capabilities, governments and international bodies are racing to establish governance frameworks before deployment outpaces oversight capacity.

This document surveys the major regulatory developments as of 2024, including the EU AI Act, US executive actions, international agreements, and voluntary industry commitments.

## The EU AI Act

The EU AI Act (entered into force August 2024) is the world's first comprehensive, binding legal framework for AI regulation. It takes a risk-based approach, classifying AI systems into four tiers:

### Risk Tiers

**Unacceptable Risk (Prohibited):**
AI applications that pose unacceptable threats to fundamental rights are banned outright. This includes:
- Real-time remote biometric identification in public spaces (with narrow exceptions for law enforcement)
- Social scoring systems by governments
- Manipulation of human behavior to circumvent free will
- AI systems that exploit vulnerabilities of specific groups (children, elderly, disabled)

**High Risk:**
AI systems in high-stakes domains require conformity assessments, technical documentation, human oversight, and registration in an EU database before deployment. High-risk categories include:
- Critical infrastructure (water, energy, transportation)
- Educational and vocational training
- Employment and HR management
- Essential private and public services
- Law enforcement and border control
- Administration of justice

**Limited Risk:**
Systems with specific transparency obligations. Chatbots must disclose that users are interacting with AI. Deepfakes must be labeled. No conformity assessment required.

**Minimal Risk:**
Most AI systems fall here and face no specific requirements under the Act.

### General-Purpose AI (GPAI) Provisions

The EU AI Act includes specific provisions for General-Purpose AI Models (GPAIs) — large foundation models that can be used across many tasks. All GPAI providers must:
- Prepare technical documentation and model cards
- Comply with EU copyright law and provide training data summaries
- Publish summaries of training data

**High-capability GPAI models** (above 10^25 FLOPs training compute threshold) face additional requirements:
- Conduct and document adversarial testing (red teaming)
- Report serious incidents to the EU AI Office
- Ensure adequate cybersecurity protections

**Penalties:** Up to €35 million or 7% of global annual turnover for prohibited AI violations; up to €15 million or 3% for other violations.

### EU AI Office

The EU AI Office, established within the European Commission, is responsible for overseeing GPAI models. It develops codes of practice for GPAI compliance, coordinates enforcement across member states, and can directly supervise frontier model providers.

## United States: Executive Order on AI (October 2023)

The Biden administration's Executive Order on the Safe, Secure, and Trustworthy Development and Use of Artificial Intelligence (October 30, 2023) established the most comprehensive US federal AI policy to date.

Key provisions:
- **Dual-use model reporting:** Developers of foundation models above a compute threshold (currently 10^26 FLOPs) must report safety test results to the federal government before deployment
- **NIST AI Risk Management Framework (AI RMF):** Federal agencies must adopt NIST's AI RMF for risk management
- **AI safety standards:** NIST tasked with developing standards for red-teaming and evaluation of dual-use AI capabilities
- **Biosecurity:** Specific provisions for AI models with biological design capabilities
- **Workforce and immigration:** Measures to attract AI talent to the US

The EO was largely rescinded by the subsequent administration in January 2025, highlighting the fragility of executive action as a governance mechanism.

## International Agreements

### Bletchley Declaration (November 2023)

The UK hosted the first global AI Safety Summit at Bletchley Park, resulting in the Bletchley Declaration — the first international agreement specifically addressing frontier AI risks.

28 countries signed, including the US, UK, EU, China, India, and major AI-developing nations. Key commitments:
- Recognition that frontier AI poses potential "catastrophic" risks that require international cooperation
- Commitment to national-level safety testing of frontier models before deployment
- Establishment of regular international AI safety summits

The Bletchley Declaration is notable for including China — a rare point of US-China cooperation on technology governance.

### UK AI Safety Institute (AISI)

The UK established the AI Safety Institute as the world's first government body specifically dedicated to evaluating frontier AI safety. AISI conducts pre-deployment evaluations of frontier models (working with labs including Anthropic, Google DeepMind, and OpenAI) and publishes safety reports.

A US counterpart, the US AI Safety Institute (within NIST), was established following the Biden EO.

## Voluntary Industry Commitments

In July 2023, seven leading AI companies (Anthropic, Google, Meta, Microsoft, OpenAI, Amazon, and Inflection) made voluntary commitments to the White House covering:

- **Safety testing:** Committing to share safety test results and red team findings across companies and with governments
- **Watermarking:** Developing technical mechanisms (e.g., cryptographic watermarks, provenance metadata) to identify AI-generated content
- **Security information sharing:** Sharing information about AI safety risks with governments and civil society
- **Research investment:** Committing to research on interpretability, robustness, and societal risks

These voluntary commitments are non-binding and have been criticized as insufficient without enforcement mechanisms.

## China's Regulatory Approach

China's generative AI regulations (effective August 2023) require:
- Security assessments before deploying generative AI for public services
- Labeling of AI-generated content
- Training data must not contain illegal content; providers are responsible for content quality
- Alignment with "core socialist values" and national security requirements

China's approach emphasizes domestic content control alongside technical safety requirements.

## Key Tensions in AI Governance

**Innovation vs. precaution:** Heavy-handed regulation may slow beneficial AI development, while light-touch approaches risk insufficient safety oversight.

**National security vs. openness:** Governments want to maintain competitive AI advantages while also sharing safety information internationally.

**Pre-deployment vs. post-deployment:** Most frameworks focus on pre-deployment testing, but many harms emerge only after deployment at scale.

**Compute thresholds:** Using training compute as a regulatory trigger is pragmatic but imperfect — some dangerous models may be trained efficiently below thresholds.

AI governance is a rapidly evolving field, with frameworks being updated faster than regulatory cycles typically allow, creating a persistent gap between regulatory intent and technical reality.
