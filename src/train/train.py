
import os
import torch
from unsloth import FastLanguageModel, PatchFastRL
from trl import GRPOTrainer, GRPOConfig, SFTTrainer
from transformers import TrainingArguments
from datasets import load_dataset
from src.train.reward_function import VeriSpanRewardFunction
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Patch for GRPO support in Unsloth
PatchFastRL()

def format_reward_data(example):
    """
    Extracts snippets from the grounding_report for the reward function.
    The reward function expects a list of snippets per sample.
    """
    snippets = []
    if "grounding_report" in example:
        for claim in example["grounding_report"]:
            if claim.get("tavily_snippet"):
                snippets.append(claim["tavily_snippet"])
    
    return {
        "prompt": example["question"],
        "tavily_snippets": snippets
    }

def train():
    # 1. Configuration
    # Using Llama-3.1-8B-Instruct by default for better compatibility with consumer GPUs.
    # For Llama-3.3-70B, you'll need ~40GB+ VRAM even in 4-bit.
    model_name = "unsloth/Llama-3.1-8B-Instruct-bnb-4bit" 
    dataset_path = "data/synthesis_results.jsonl"
    output_dir = "checkpoints/verispan-llama-rlvr"
    
    if not os.path.exists(dataset_path):
        print(f"❌ Error: Dataset not found at {dataset_path}. Run synthesis first!")
        return

    # 2. Load Model & Tokenizer
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name = model_name,
        max_seq_length = 2048,
        load_in_4bit = True,
        fast_inference = True,
    )

    # 3. Add LoRA Adapters
    model = FastLanguageModel.get_peft_model(
        model,
        r = 16,
        target_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        lora_alpha = 16,
        lora_dropout = 0,
        bias = "none",
    )

    # 4. Load & Prep Dataset
    print(f"📊 Loading dataset from {dataset_path}...")
    dataset = load_dataset("json", data_files=dataset_path, split="train")
    dataset = dataset.map(format_reward_data)

    # 5. Define Reward Function
    # Similarity threshold 0.6 matches the PROJECT.md "strict" grounding requirement
    reward_fn = VeriSpanRewardFunction(similarity_threshold=0.6)

    # 6. GRPO Training (The Reinforcement Stage)
    # This stage penalizes hallucinations (-5) and rewards verified facts (+1)
    training_args = GRPOConfig(
        output_dir = output_dir,
        learning_rate = 5e-6,
        per_device_train_batch_size = 1,
        gradient_accumulation_steps = 8, # Effective batch size = 8
        max_steps = 500,                 # Adjust based on dataset size
        save_steps = 50,
        logging_steps = 5,
        num_generations = 4,             # Compare 4 responses per prompt
        max_completion_length = 1024,
        report_to = "none",              # Change to "wandb" if you have it
    )

    trainer = GRPOTrainer(
        model = model,
        reward_funcs = [reward_fn],
        args = training_args,
        train_dataset = dataset,
        tokenizer = tokenizer,
    )

    print("🚀 Starting VeriSpan RLVR (Reinforcement Learning with Verifiable Rewards) Training...")
    trainer.train()
    
    # 7. Save the final model
    print(f"💾 Saving fine-tuned adapters to {output_dir}...")
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    print(f"✅ Training Complete. Model saved to {output_dir}")

if __name__ == "__main__":
    train()
