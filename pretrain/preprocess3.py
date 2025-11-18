import os
import torch
from datasets import load_dataset
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    Trainer,
    TrainingArguments,
    DataCollatorForLanguageModeling,
    LlamaTokenizer,
)
from pathlib import Path

# --- Configuration for Single-GPU FP32 Training ---
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

# --- Path Configurations ---
BASE_DIR = Path("/scratch/hemang.jain/lma/mp-1/mini-project-slm-AryaTopale")
PRETRAIN = Path("pretrain")
TOK = Path("tokenizer")
PROCESSED_DATASET_PATH = BASE_DIR / PRETRAIN / "processed_model_data"
TOKENIZER_PATH = BASE_DIR / TOK / "tokenizer_models" / "multilingual_spm_coverage_99995.model"
OUTPUT_DIR = BASE_DIR / "models" / "gemma3-150m-multilingual"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# --- Training Hyperparameters ---
MAX_TRAIN_STEPS = 200_000
PER_DEVICE_TRAIN_BATCH_SIZE = 8
PER_DEVICE_EVAL_BATCH_SIZE = 8
GRADIENT_ACCUMULATION_STEPS = 2
LEARNING_RATE = 3e-4
WARMUP_RATIO = 0.03
SHUFFLE_BUFFER_SIZE = 10_000
MODEL_MAX_LENGTH = 512
SAVE_STEPS = 5_000
LOGGING_STEPS = 50
EVAL_STEPS = 5_000


def main():
    print("--- Loading tokenizer ---")
    tokenizer = LlamaTokenizer(vocab_file=str(TOKENIZER_PATH))
    tokenizer.pad_token = "<pad>"
    tokenizer.padding_side = "right"

    print("--- Loading and tokenizing dataset using streaming ---")
    train_file = str(PROCESSED_DATASET_PATH / "train.txt")
    eval_file = str(PROCESSED_DATASET_PATH / "val.txt")

    raw_train_dataset = load_dataset("text", data_files=train_file, split="train", streaming=True)
    raw_eval_dataset = load_dataset("text", data_files=eval_file, split="train", streaming=True)

    def tokenize_function(examples):
        return tokenizer(
            examples["text"],
            truncation=True,
            max_length=MODEL_MAX_LENGTH,
        )

    tokenized_train_dataset = raw_train_dataset.map(tokenize_function, batched=True, remove_columns=["text"])
    tokenized_eval_dataset = raw_eval_dataset.map(tokenize_function, batched=True, remove_columns=["text"])

    train_dataset = tokenized_train_dataset.shuffle(seed=42, buffer_size=SHUFFLE_BUFFER_SIZE)
    eval_dataset = tokenized_eval_dataset
    print("Datasets loaded and tokenization applied.")

    print("--- Defining Gemma-3-like 150M model configuration ---")
    config_dict = {
        "vocab_size": tokenizer.vocab_size,
        "hidden_size": 896,          # ~150M params
        "intermediate_size": 2048,
        "num_hidden_layers": 12,
        "num_attention_heads": 14,
        "num_key_value_heads": 2,
        "head_dim": 64,
        "max_position_embeddings": MODEL_MAX_LENGTH,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
        "attention_bias": False,
        "attention_dropout": 0.0,
        "hidden_dropout": 0.0,
        "use_cache": True,
        "tie_word_embeddings": True,
        "torch_dtype": "float32",
        # Tokens
        "pad_token_id": tokenizer.pad_token_id,
        "unk_token_id": getattr(tokenizer, 'unk_token_id', 0),
        "bos_token_id": getattr(tokenizer, 'bos_token_id', 1),
        "eos_token_id": getattr(tokenizer, 'eos_token_id', 2),
    }

    config = AutoConfig.for_model("gemma2", **config_dict)

    print("--- Instantiating Gemma-3-style model from scratch ---")
    model = AutoModelForCausalLM.from_config(config)
    print(f"Model created with ~{sum(p.numel() for p in model.parameters())/1e6:.2f}M parameters.")

    print("--- Setting up training arguments ---")
    training_args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        max_steps=MAX_TRAIN_STEPS,
        per_device_train_batch_size=PER_DEVICE_TRAIN_BATCH_SIZE,
        per_device_eval_batch_size=PER_DEVICE_EVAL_BATCH_SIZE,
        gradient_accumulation_steps=GRADIENT_ACCUMULATION_STEPS,
        learning_rate=LEARNING_RATE,
        lr_scheduler_type="cosine",
        warmup_ratio=WARMUP_RATIO,
        weight_decay=0.01,
        save_strategy="steps",
        save_steps=SAVE_STEPS,
        logging_strategy="steps",
        logging_steps=LOGGING_STEPS,
        eval_strategy="steps",
        eval_steps=EVAL_STEPS,
        fp16=torch.cuda.is_available(),
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        report_to=None,
    )

    print("--- Initializing Trainer ---")
    data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        tokenizer=tokenizer,
        data_collator=data_collator,
    )

    print("\nStarting training!")
    trainer.train()

    print("--- Saving final model ---")
    final_model_path = OUTPUT_DIR / "final_model"
    trainer.save_model(final_model_path)
    print(f"Final model and tokenizer saved to {final_model_path}")
    print("--- Training complete! ---")


if __name__ == "__main__":
    main()
