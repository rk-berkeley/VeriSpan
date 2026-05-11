# VeriSpan — Architect Plan

> **Goal:** End-to-end pipeline that synthesises fact-grounded instruction-tuning data
> using a Teacher-Student-Verifier loop, fine-tunes **Llama-3.3** (student) with
> **RLVR + GRPO/ORPO** via Unsloth, and serves a **Gradio 5.0** UI with green/yellow/red
> trust highlighting — solving the "confident liar" problem in LLMs.

---

## 1. Workspace Layout

```
VeriSpan/
├── data/                        # Raw seed data + synthesised JSONL datasets
│   └── .gitkeep
│
├── src/
│   ├── synthesis/               # Data Factory — multi-agent swarm
│   │   ├── download_seeds.py    # Streams & filters Open-Orca seed prompts
│   │   └── generate_data.py     # 3-stage pipeline: Thinker → Verifier → Labeler
│   │
│   ├── train/                   # Fine-tuning — Unsloth RLVR training
│   │   ├── reward_function.py   # RLVR reward: +1 verified URL, -5 hallucination
│   │   └── train.py             # Unsloth SFT → GRPO → ORPO training script
│   │
│   ├── eval/                    # Evaluation — TruthfulQA, HaluEval, HHEM
│   │   └── benchmark.py         # Automated benchmark runner
│   │
│   └── ui/                      # Inference UI — Gradio 5.0 apps
│       └── app.py               # Green/Yellow/Red fact-pill chat interface
│
├── PROJECT.md                   # Technical context & specifications
├── .env                         # API keys & tokens (not committed)
├── requirements.txt             # Python dependencies
└── architect_plan.md            # This document
```

---

## 2. Core Architecture: Teacher-Student-Verifier Loop

### Teacher (Stage 1 — `src/synthesis/generate_data.py`)

| Role | Implementation |
|---|---|
| **Teacher LLM** | DeepSeek-R1 (`deepseek-reasoner`) — generates chain-of-thought reasoning traces |
| **Research Agent** | Tavily Search API — finds real-world verifiable evidence |
| **Verification Agent** | Gemini 2.0 Flash — extracts atomic claims & judges Tavily results |
| **Critic Agent** | DeepSeek-Chat — labels response with XML fact tags + source URLs |

**Flow:**
```
Seed prompt → DeepSeek-R1 (reasoning) → Gemini (claim extraction) →
Tavily (search) → Gemini (grounding) → DeepSeek-Chat (XML labeling) →
Tagged JSONL dataset
```

### Student (Stage 2 — `src/train/`)

| Responsibility | Tool |
|---|---|
| Base student model | **Llama-3.3** (primary) or **Mistral** (alternative) |
| Memory-efficient training | Unsloth (4-bit QLoRA) |
| Reward function | RLVR: +1 verified URL, +0.5 uncertainty admission, -5 hallucination |
| Optimization stages | **SFT → GRPO → ORPO** (sequential) |
| Model download | Hugging Face Hub (`HF_TOKEN`) |
| Checkpointing | Local `/checkpoints/` or HF Hub push |

**Flow:**
```
Tagged JSONL → Unsloth SFTTrainer → GRPO (group draft comparison) →
ORPO (chosen/rejected pairs) → LoRA adapter → Merged model
```

### Verifier (Stage 3 — `src/eval/`)

| Responsibility | Tool |
|---|---|
| Factual precision | Custom span-level evaluation (Target >90%) |
| Hallucination detection | Vectara HHEM 2.3 (Target >0.95) |
| Abstention accuracy | Custom metric (Target >80%) |
| Benchmarks | TruthfulQA, HaluEval |
| Ablation | With/without RLVR comparison |

---

## 3. Training & Optimization Strategy

### Reinforcement Learning with Verifiable Rewards (RLVR)

The reward function (`src/train/reward_function.py`) incentivises factual accuracy:

| Signal | Reward | Description |
|---|---|---|
| Verified claim with URL | **+1.0** | Green-tagged fact backed by Tavily source |
| Uncertainty admission | **+0.5** | Yellow-tagged claim the model admits it can't fully verify |
| Hallucination | **-5.0** | Red-tagged claim that contradicts evidence (asymmetric to discourage) |

### Optimization Pipeline

1. **SFT** — Supervised fine-tuning on the tagged JSONL dataset
2. **GRPO** — Group Relative Policy Optimization: generates groups of draft responses, compares and improves general reasoning quality
3. **ORPO** — Odds Ratio Preference Optimization: combines SFT with preference optimization using (chosen, rejected) data pairs from critic agent

---

## 4. UI/UX: Gradio 5.0 Fact Intelligence Terminal

The frontend renders XML `<fact>` tags as color-coded visual trust indicators:

| Color | Meaning | Rendering |
|---|---|---|
| 🟢 **Green** | Verified — backed by real source URL | Pill with ✓ + hover tooltip showing source |
| 🟡 **Yellow** | Uncertain — some evidence, not fully verified | Pill with ? indicator |
| 🔴 **Red** | Hallucination — contradicted by evidence | Strikethrough + ⚠ warning label |

---

## 5. Success Metrics (KPIs)

| Metric | Target | Tool |
|---|---|---|
| Span-level Factual Precision | >90% | Custom evaluator |
| Hallucination Rate | >0.95 (HHEM score) | Vectara HHEM 2.3 |
| Abstention Accuracy | >80% | Custom metric |

---

## 6. Dependency Stack

```
# requirements.txt
unsloth              # Fast QLoRA fine-tuning (4-bit, Flash-Attention 2)
trl>=0.12.0          # GRPOTrainer, ORPOTrainer
tavily-python        # Web-search augmentation for seed data
gradio>=5.0          # Inference & demo UI
python-dotenv        # .env loading for API keys
openai>=1.30.0       # DeepSeek & Gemini API (OpenAI-compatible)
datasets             # HuggingFace dataset streaming
tqdm                 # Progress bars
vectara-hhem         # HHEM 2.3 hallucination evaluation
lm-eval              # TruthfulQA & HaluEval benchmarks
```

---

## 7. Environment Variables (`.env`)

| Variable | Purpose |
|---|---|
| `TAVILY_API_KEY` | Tavily Search API — web retrieval during synthesis |
| `DEEPSEEK_API_KEY` | DeepSeek LLM API — Teacher (R1) + Critic (chat) |
| `GEMINI_API_KEY` | Gemini API — Verification Agent (claim extraction & grounding) |
| `HF_TOKEN` | Hugging Face token — Llama-3.3 download & Hub push |

> Add `.env` to `.gitignore` — never commit secrets to version control.

---

## 8. Recommended `.gitignore` Additions

```gitignore
.env
__pycache__/
*.pyc
checkpoints/
*.gguf
*.safetensors
wandb/
```

---

## 9. Next Steps

- [ ] Download seed data: `python -m src.synthesis.download_seeds --count 2000`
- [ ] Configure `.env` with real API keys
- [ ] Run synthesis swarm: `python -m src.synthesis.generate_data --dry-run 5`
- [ ] Full synthesis run: `python -m src.synthesis.generate_data --workers 4`
- [ ] Implement GRPO/ORPO training stages in `src/train/train.py`
- [ ] Implement evaluation benchmarks in `src/eval/benchmark.py`
- [ ] Run ablation study: with/without RLVR
- [ ] Launch Gradio UI: `python -m src.ui.app`
