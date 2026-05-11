# VeriSpan: Fact Intelligence Terminal

VeriSpan is a "Humble AI" agent fine-tuned using **Reinforcement Learning from Verifiable Rewards (RLVR)**. Unlike standard LLMs that confidently hallucinate, VeriSpan is trained to cross-reference its internal knowledge with live search snippets and explicitly output its confidence level using a custom XML grammar.

## The Problem
Standard LLMs suffer from "confident hallucinations." They present unverified guesses with the exact same tone as established facts. 

## The VeriSpan Solution
VeriSpan uses a custom GRPO (Group Relative Policy Optimization) reward function to enforce **Calibration**. 
1. **Green Tags**: The model provides a fact and cites a specific, retrieved URL to prove it.
2. **Yellow Tags**: The model states a fact based on its internal weights, but explicitly flags it as unverified because it lacks search corroboration.
3. **Red Tags**: The model actively flags a user's prompt as containing a temporal or factual hallucination.

## Architecture: Teacher-Student-Verifier Loop

*   **Teacher Model:** DeepSeek-R1 (Generates reasoning traces)
*   **Verifier System:** Tavily Web Search API (Provides ground-truth snippets)
*   **Student Model:** Llama-3.1 8B Instruct (Fine-tuned via RLVR)
*   **UI Frontend:** Gradio 5.0 (Parses XML into color-coded trust indicators)

## Setup & Inference

### Local Demo Mode (No GPU Required)
You can run the interactive UI using pre-cached model outputs to demonstrate the capability without needing local compute.
```bash
pip install -r requirements.txt
python src/ui/app.py
```

### Live Colab Inference (A100 Required)
To run live fact-checking, the model requires an NVIDIA A100 GPU. Load the LoRA adapters (`/models/verispan-llama-rlvr`) into Unsloth's `FastLanguageModel` and launch the Gradio interface with `share=True` to create a public bridge.
