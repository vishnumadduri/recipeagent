"""
AgentRecipe LoRA Fine-tuning Script
=====================================
Trains Llama 3.2 (3B or 1B) on AgentRecipe tool-calling conversations using LoRA.
Uses unsloth for 2x faster training with less VRAM.

Two training modes:
  SFT  — learns correct tool-call sequences from complete conversations
  DPO  — additionally penalises specific failure modes (plain text, missing options, wrong order)

Recommended workflow:
  1. python generate_data.py --mode both       # generate SFT + DPO data
  2. python train_lora.py --mode sft           # SFT first (teaches the pattern)
  3. python train_lora.py --mode dpo           # DPO second (eliminates failure modes)
  4. python train_lora.py --mode sft --gguf q4_k_m  # export to Ollama

Recommended hardware:
  - 3B model: 8 GB VRAM (RTX 3070/4060 or better)
  - 1B model: 4 GB VRAM
"""

import argparse
import json
import os
import sys
from pathlib import Path

import torch
from datasets import Dataset

# ── Config ────────────────────────────────────────────────────────────────────
MODELS = {
    "3b": "unsloth/Llama-3.2-3B-Instruct",
    "1b": "unsloth/Llama-3.2-1B-Instruct",
}

SFT_DATA_PATH = Path(__file__).parent / "training_data.jsonl"
DPO_DATA_PATH = Path(__file__).parent / "dpo_data.jsonl"
OUTPUT_DIR = Path(__file__).parent / "lora_output"
MERGED_DIR = Path(__file__).parent / "merged_model"

# DPO hyperparameters
DPO_BETA = 0.1       # KL-penalty weight. Lower = more aggressive preference learning.
DPO_MAX_LENGTH = 2048

# LoRA hyperparameters — tuned for tool-calling compliance
LORA_R = 16           # Rank. Higher = more capacity but more VRAM. 16 is good.
LORA_ALPHA = 16       # Usually equal to r
LORA_DROPOUT = 0.05
LORA_TARGET_MODULES = [
    "q_proj", "k_proj", "v_proj", "o_proj",       # attention
    "gate_proj", "up_proj", "down_proj",            # FFN — critical for tool call format
]

MAX_SEQ_LENGTH = 4096
LEARNING_RATE = 2e-4
WARMUP_RATIO = 0.05
LR_SCHEDULER = "cosine"
WEIGHT_DECAY = 0.01

# ── Tool schema for apply_chat_template ───────────────────────────────────────
# Import from generate_data.py (same directory)
sys.path.insert(0, str(Path(__file__).parent))
from generate_data import TOOLS_SCHEMA, SYSTEM_PROMPT


def _load_jsonl(path: Path) -> list[dict]:
    rows = []
    with open(path) as f:
        for i, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as e:
                print(f"Skipping line {i+1}: {e}")
    return rows


def load_sft_dataset(tokenizer) -> Dataset:
    """Load SFT conversations and apply the Llama 3.2 chat template."""
    if not SFT_DATA_PATH.exists():
        raise FileNotFoundError(
            f"SFT data not found at {SFT_DATA_PATH}.\n"
            "Run: python generate_data.py --mode sft"
        )

    raw = _load_jsonl(SFT_DATA_PATH)
    print(f"Loaded {len(raw)} SFT conversations")

    texts, skipped = [], 0
    for ex in raw:
        try:
            text = tokenizer.apply_chat_template(
                ex["messages"],
                tools=TOOLS_SCHEMA,
                tokenize=False,
                add_generation_prompt=False,
            )
            texts.append({"text": text})
        except Exception as e:
            skipped += 1
            if skipped <= 3:
                print(f"Warning: skipping SFT example: {e}")

    if skipped:
        print(f"Skipped {skipped} SFT examples due to template errors")
    print(f"Formatted {len(texts)} SFT examples")
    return Dataset.from_list(texts)


def load_dpo_dataset(tokenizer) -> Dataset:
    """Load DPO (chosen, rejected) pairs and apply the chat template to each side."""
    if not DPO_DATA_PATH.exists():
        raise FileNotFoundError(
            f"DPO data not found at {DPO_DATA_PATH}.\n"
            "Run: python generate_data.py --mode dpo"
        )

    raw = _load_jsonl(DPO_DATA_PATH)
    print(f"Loaded {len(raw)} DPO pairs")

    rows, skipped = [], 0
    for ex in raw:
        try:
            # apply_chat_template formats the full conversation including the
            # final assistant turn — DPO trainer splits at the last assistant msg
            chosen_text = tokenizer.apply_chat_template(
                ex["chosen"],
                tools=TOOLS_SCHEMA,
                tokenize=False,
                add_generation_prompt=False,
            )
            rejected_text = tokenizer.apply_chat_template(
                ex["rejected"],
                tools=TOOLS_SCHEMA,
                tokenize=False,
                add_generation_prompt=False,
            )
            rows.append({"chosen": chosen_text, "rejected": rejected_text})
        except Exception as e:
            skipped += 1
            if skipped <= 3:
                print(f"Warning: skipping DPO pair: {e}")

    if skipped:
        print(f"Skipped {skipped} DPO pairs due to template errors")
    print(f"Formatted {len(rows)} DPO pairs")
    return Dataset.from_list(rows)


def get_token_stats(dataset: Dataset, tokenizer) -> None:
    """Print token length statistics to help tune MAX_SEQ_LENGTH."""
    lengths = [len(tokenizer.encode(ex["text"])) for ex in dataset]
    print(f"\nToken length stats:")
    print(f"  min={min(lengths)}  max={max(lengths)}  avg={sum(lengths)/len(lengths):.0f}")
    over = sum(1 for l in lengths if l > MAX_SEQ_LENGTH)
    if over:
        print(f"  WARNING: {over} examples exceed MAX_SEQ_LENGTH={MAX_SEQ_LENGTH} (will be truncated)")


def _load_model(model_name: str, full_precision: bool):
    from unsloth import FastLanguageModel
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=model_name,
        max_seq_length=MAX_SEQ_LENGTH,
        dtype=None,
        load_in_4bit=not full_precision,
    )
    model = FastLanguageModel.get_peft_model(
        model,
        r=LORA_R,
        target_modules=LORA_TARGET_MODULES,
        lora_alpha=LORA_ALPHA,
        lora_dropout=LORA_DROPOUT,
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=42,
        use_rslora=False,
    )
    return model, tokenizer


def train_sft(model, tokenizer, args):
    from trl import SFTConfig, SFTTrainer, train_on_responses_only

    dataset = load_sft_dataset(tokenizer)
    if args.stats:
        get_token_stats(dataset, tokenizer)

    split = dataset.train_test_split(test_size=0.1, seed=42)
    use_bf16 = torch.cuda.is_bf16_supported()

    print(f"\nEffective batch size: {args.batch_size * args.grad_accum}")

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=split["train"],
        eval_dataset=split["test"],
        args=SFTConfig(
            output_dir=str(OUTPUT_DIR),
            num_train_epochs=args.epochs,
            per_device_train_batch_size=args.batch_size,
            per_device_eval_batch_size=args.batch_size,
            gradient_accumulation_steps=args.grad_accum,
            warmup_ratio=WARMUP_RATIO,
            learning_rate=LEARNING_RATE,
            weight_decay=WEIGHT_DECAY,
            lr_scheduler_type=LR_SCHEDULER,
            fp16=not use_bf16,
            bf16=use_bf16,
            logging_steps=10,
            eval_strategy="steps",
            eval_steps=50,
            save_steps=100,
            save_total_limit=2,
            load_best_model_at_end=True,
            metric_for_best_model="eval_loss",
            dataset_text_field="text",
            max_seq_length=MAX_SEQ_LENGTH,
            packing=False,
            report_to="none",
            seed=42,
        ),
    )

    # Loss only on assistant tokens — critical for tool-call training
    trainer = train_on_responses_only(
        trainer,
        instruction_part="<|start_header_id|>user<|end_header_id|>\n\n",
        response_part="<|start_header_id|>assistant<|end_header_id|>\n\n",
    )

    print(f"\nSFT training for {args.epochs} epoch(s)...")
    stats = trainer.train()
    print(f"SFT complete — {stats.metrics['train_runtime']:.0f}s | loss={stats.metrics['train_loss']:.4f}")
    return model, tokenizer


def train_dpo(model, tokenizer, args):
    """
    DPO fine-tunes on (chosen, rejected) pairs so the model learns to:
      - always call tools instead of responding in plain text
      - always include 'options' in request_user_input
      - follow the correct tool order
    Run AFTER SFT so the model already knows the correct pattern.
    """
    from trl import DPOConfig, DPOTrainer

    dataset = load_dpo_dataset(tokenizer)
    split = dataset.train_test_split(test_size=0.1, seed=42)
    use_bf16 = torch.cuda.is_bf16_supported()

    dpo_output = OUTPUT_DIR / "dpo"
    dpo_output.mkdir(parents=True, exist_ok=True)

    print(f"\nEffective batch size: {args.batch_size * args.grad_accum}")

    trainer = DPOTrainer(
        model=model,
        ref_model=None,  # None = use implicit reference (more memory efficient)
        tokenizer=tokenizer,
        train_dataset=split["train"],
        eval_dataset=split["test"],
        args=DPOConfig(
            output_dir=str(dpo_output),
            num_train_epochs=args.epochs,
            per_device_train_batch_size=args.batch_size,
            per_device_eval_batch_size=args.batch_size,
            gradient_accumulation_steps=args.grad_accum,
            warmup_ratio=WARMUP_RATIO,
            learning_rate=LEARNING_RATE * 0.5,  # lower LR for DPO
            weight_decay=WEIGHT_DECAY,
            lr_scheduler_type=LR_SCHEDULER,
            fp16=not use_bf16,
            bf16=use_bf16,
            logging_steps=5,
            eval_strategy="steps",
            eval_steps=30,
            save_steps=50,
            save_total_limit=2,
            report_to="none",
            beta=DPO_BETA,
            max_length=DPO_MAX_LENGTH,
            max_prompt_length=DPO_MAX_LENGTH // 2,
            seed=42,
        ),
    )

    print(f"\nDPO training for {args.epochs} epoch(s)...")
    stats = trainer.train()
    print(f"DPO complete — {stats.metrics['train_runtime']:.0f}s | loss={stats.metrics['train_loss']:.4f}")
    return model, tokenizer


def train(args):
    try:
        from unsloth import FastLanguageModel  # noqa: F401
    except ImportError:
        print("ERROR: unsloth not installed. Run: pip install -r requirements.txt")
        sys.exit(1)

    model_name = MODELS[args.model]
    print(f"\nLoading model: {model_name}")
    print(f"Mode: {args.mode}  |  4-bit: {'no' if args.full_precision else 'yes'}")

    model, tokenizer = _load_model(model_name, args.full_precision)
    print("\nTrainable parameters:")
    model.print_trainable_parameters()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if args.mode == "sft":
        model, tokenizer = train_sft(model, tokenizer, args)
    elif args.mode == "dpo":
        model, tokenizer = train_dpo(model, tokenizer, args)
    elif args.mode == "sft+dpo":
        # SFT first, then DPO on the same model
        model, tokenizer = train_sft(model, tokenizer, args)
        print("\nStarting DPO phase on the SFT-trained model...")
        model, tokenizer = train_dpo(model, tokenizer, args)

    # Save final LoRA adapter
    model.save_pretrained(str(OUTPUT_DIR))
    tokenizer.save_pretrained(str(OUTPUT_DIR))
    print(f"\nLoRA adapter saved → {OUTPUT_DIR}/")

    # ── Optional: merge LoRA into full model ──────────────────────────────────
    if args.merge or args.gguf:
        print("\nMerging LoRA adapter into base model...")
        MERGED_DIR.mkdir(parents=True, exist_ok=True)
        model.save_pretrained_merged(str(MERGED_DIR), tokenizer, save_method="merged_16bit")
        print(f"Merged model saved → {MERGED_DIR}/")

    # ── Optional: export GGUF for Ollama ─────────────────────────────────────
    if args.gguf:
        quant = args.gguf
        gguf_path = Path(__file__).parent / f"agentrecipe_{quant}.gguf"
        print(f"\nExporting GGUF ({quant}) → {gguf_path}")
        model.save_pretrained_gguf(str(gguf_path.with_suffix("")), tokenizer, quantization_method=quant)
        print(f"GGUF saved → {gguf_path}")

        modelfile_path = Path(__file__).parent / "Modelfile"
        modelfile_path.write_text(
            f'FROM ./{gguf_path.name}\n\n'
            f'SYSTEM """\n{SYSTEM_PROMPT}\n"""\n\n'
            f'PARAMETER temperature 0.1\n'
            f'PARAMETER num_predict 1024\n'
        )
        print(f"Modelfile written → {modelfile_path}")
        print("\nTo load in Ollama:")
        print(f"  cd {Path(__file__).parent}")
        print(f"  ollama create agentrecipe-ft -f Modelfile")
        print(f"  # Then in .env: OLLAMA_MODEL=agentrecipe-ft")


def main():
    parser = argparse.ArgumentParser(description="Train AgentRecipe LoRA")
    parser.add_argument(
        "--model", choices=["1b", "3b"], default="3b",
        help="Model size: 1b (~4GB VRAM) or 3b (~8GB VRAM). Default: 3b"
    )
    parser.add_argument("--epochs", type=int, default=3, help="Training epochs (default: 3)")
    parser.add_argument(
        "--batch-size", dest="batch_size", type=int, default=2,
        help="Per-device batch size (default: 2, reduce to 1 if OOM)"
    )
    parser.add_argument(
        "--grad-accum", dest="grad_accum", type=int, default=4,
        help="Gradient accumulation steps (default: 4)"
    )
    parser.add_argument(
        "--full-precision", dest="full_precision", action="store_true",
        help="Disable 4-bit quantization (needs more VRAM)"
    )
    parser.add_argument(
        "--mode", choices=["sft", "dpo", "sft+dpo"], default="sft",
        help=(
            "sft: supervised fine-tuning on correct conversations (run first)\n"
            "dpo: preference learning on (good, bad) pairs (run after sft)\n"
            "sft+dpo: run both in sequence (recommended)"
        ),
    )
    parser.add_argument(
        "--merge", action="store_true",
        help="Merge LoRA adapter into full model after training"
    )
    parser.add_argument(
        "--gguf", type=str, metavar="QUANT",
        help="Export GGUF for Ollama. Options: q4_k_m (recommended), q8_0, f16"
    )
    parser.add_argument(
        "--stats", action="store_true",
        help="Print token length statistics before training"
    )
    args = parser.parse_args()

    if args.mode in ("sft", "sft+dpo") and not SFT_DATA_PATH.exists():
        print(f"SFT data not found: {SFT_DATA_PATH}")
        print("Run first: python generate_data.py --mode sft")
        sys.exit(1)

    if args.mode in ("dpo", "sft+dpo") and not DPO_DATA_PATH.exists():
        print(f"DPO data not found: {DPO_DATA_PATH}")
        print("Run first: python generate_data.py --mode dpo")
        sys.exit(1)

    train(args)


if __name__ == "__main__":
    main()
