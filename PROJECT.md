# Project Verity (VeriSpan) - Technical Context

## Project Overview
[cite_start]Project Verity is a system designed to address the "confident liar" problem in LLMs—where models provide ungrounded, hallucinated answers[cite: 42, 43]. [cite_start]The goal is to build a fine-tuned model (Llama-3.3 or Mistral) that generates verifiable responses with associated trust factors and dynamic text highlighting[cite: 1, 2].

## Core Architecture: Teacher-Student-Verifier Loop
[cite_start]The system utilizes a knowledge distillation framework[cite: 7, 54, 56]:
* [cite_start]**Teachers:** High-reasoning models (Deepseek-R1 or GPT-o3) create synthetic datasets with original reasoning traces[cite: 8, 31, 55].
* [cite_start]**Student:** Llama-3.3 is the primary student model, chosen for its balance of efficiency and learning effectiveness[cite: 9, 55].
* [cite_start]**Verifier:** An automated script/agent checks claims against the **Tavily Search API**[cite: 11, 30, 58].

## Training & Optimization Strategy
[cite_start]We use **Reinforcement Learning with Verifiable Rewards (RLVR)** to prioritize accuracy over "fancy" sounding outputs[cite: 13, 17, 57].

### Reward Logic
* [cite_start]**Positive Reward (+1):** Granted if the output contains a factual, relevant URL[cite: 16, 59].
* [cite_start]**Negative Penalty (-5):** Applied for hallucinations to strictly discourage the "hallucination process"[cite: 16, 60].

### Optimization Techniques
* [cite_start]**GRPO:** Generates groups of draft responses to compare and improve general reasoning[cite: 18, 19, 20].
* [cite_start]**ORPO:** Combines SFT with preference optimization using (chosen, rejected) data pairs[cite: 21, 22, 27].
* [cite_start]**Unsloth:** The primary framework for running training iterations[cite: 41].

## Data Strategy & Agent Roles
* [cite_start]**Research Agent:** Focused on finding real-world verifiable evidence via **Cursor** or **Google Antigravity**[cite: 26, 41].
* [cite_start]**Verification Agent:** A "Flash" or free model tasked with confirming the truth of every claim[cite: 29].
* [cite_start]**Critic Agent:** Deployed to judge synthetic data quality and ensure proper XML tag/URL formatting[cite: 32].

## UI/UX Specifications
[cite_start]The frontend (Gradio 5.0) renders XML tags to provide visual trust indicators[cite: 12, 41, 47]:
* [cite_start]**Green:** Thoroughly verified facts against real sources[cite: 2, 48].
* [cite_start]**Yellow:** Logical guesses or statements with some evidence that cannot be fully verified[cite: 2, 49, 50].
* [cite_start]**Red:** Hallucinations or errors the model has identified in its own logic[cite: 2, 51, 60].

## Success Metrics (KPIs)
* [cite_start]**Span-level Factual Precision:** Target >90%[cite: 33, 34].
* [cite_start]**Hallucination Rate:** Evaluated via Vectara HHEM 2.3 (Target >0.95)[cite: 34, 35].
* [cite_start]**Abstention Accuracy:** Measuring the model's ability to "not know" when appropriate (Target >80%)[cite: 13, 35, 36].

## Evaluation Benchmarks
[cite_start]Performance is validated through ablation studies (with/without RLVR) and automated benchmarks including **TruthfulQA** and **HaluEval**[cite: 37, 38, 39].
