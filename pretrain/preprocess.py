import os
import torch
from pathlib import Path
from datasets import load_dataset, concatenate_datasets
from transformers import (
    GemmaConfig,
    GemmaForCausalLM,
    Trainer,
    TrainingArguments,
    DataCollatorForLanguageModeling,
    PreTrainedTokenizerFast,
)

os.environ["CUDA_VISIBLE_DEVICES"] = "0"

BASE_DIR = Path("/scratch/hemang.jain/lma/mp-1/mini-project-slm-AryaTopale")
TOKENIZER_PATH = BASE_DIR / "tokenizer" / "spm_multilang.model"
OUTPUT_DIR = BASE_DIR / "models" / "gemma-3-150m-multilingual"
DATA_FILES = [
    str(BASE_DIR / "hindi" / "sangraha_hin_verified_stream.jsonl"),
    str(BASE_DIR / "english" / "sangraha_english_verified_stream.jsonl"),
    str(BASE_DIR / "assamese" / "sangraha_assamese_verified_stream.jsonl"),
]

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MAX_TRAIN_STEPS = 1000  # small for testing, scale up later
PER_DEVICE_TRAIN_BATCH_SIZE = 8
PER_DEVICE_EVAL_BATCH_SIZE = 8
MODEL_MAX_LENGTH = 1024
TRAIN_VAL_SPLIT = 0.99

def main():
    print("--- Loading tokenizer ---")
    tokenizer = PreTrainedTokenizerFast(tokenizer_file=str(TOKENIZER_PATH))
    tokenizer.pad_token = "<pad>"
    tokenizer.bos_token = "<s>"
    tokenizer.eos_token = "</s>"
    tokenizer.unk_token = "<unk>"
    tokenizer.model_max_length = MODEL_MAX_LENGTH

    print("--- Loading datasets ---")
    datasets_list = []
    for path in DATA_FILES:
        ds = load_dataset("json", data_files=path, split="train")
        datasets_list.append(ds)

    combined_dataset = concatenate_datasets(datasets_list)
    print(f"Combined dataset size: {len(combined_dataset):,}")

    # Train/validation split
    split_dataset = combined_dataset.train_test_split(
        test_size=1 - TRAIN_VAL_SPLIT, seed=42, shuffle=True
    )

    # Filter empty texts
    raw_train_dataset = split_dataset["train"].filter(lambda x: len(x["text"].strip()) > 0)
    raw_eval_dataset = split_dataset["test"].filter(lambda x: len(x["text"].strip()) > 0)

    # Optional: small subset for testing
    raw_train_dataset = raw_train_dataset.select(range(min(1000, len(raw_train_dataset))))
    raw_eval_dataset = raw_eval_dataset.select(range(min(1000, len(raw_eval_dataset))))

    print(f"Train size: {len(raw_train_dataset):,}, Eval size: {len(raw_eval_dataset):,}")

    # Tokenization
    def tokenize_fn(examples):
        return tokenizer(
            examples["text"],
            truncation=True,
            max_length=MODEL_MAX_LENGTH,
            padding="max_length",
            return_attention_mask=True,
        )

    tokenized_train_dataset = raw_train_dataset.map(
        tokenize_fn, batched=True, remove_columns=raw_train_dataset.column_names
    )
    tokenized_eval_dataset = raw_eval_dataset.map(
        tokenize_fn, batched=True, remove_columns=raw_eval_dataset.column_names
    )
    print("Datasets tokenized.")

    # Gemma config
    config = GemmaConfig(
        vocab_size=tokenizer.vocab_size,
        hidden_size=600,
        intermediate_size=1800,
        num_hidden_layers=10,
        num_attention_heads=10,
        max_position_embeddings=MODEL_MAX_LENGTH,
        tie_word_embeddings=True,
        pad_token_id=tokenizer.pad_token_id,
        bos_token_id=tokenizer.bos_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )

    model = GemmaForCausalLM(config)
    print(f"Model has ~{sum(p.numel() for p in model.parameters())/1e6:.2f}M parameters.")

    # Training args
    training_args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        max_steps=MAX_TRAIN_STEPS,
        per_device_train_batch_size=PER_DEVICE_TRAIN_BATCH_SIZE,
        per_device_eval_batch_size=PER_DEVICE_EVAL_BATCH_SIZE,
        gradient_accumulation_steps=1,
        learning_rate=3e-4,
        save_strategy="steps",
        save_steps=500,
        logging_steps=50,
        eval_strategy="steps",
        eval_steps=500,
        report_to=[],
        bf16=torch.cuda.is_bf16_supported(),
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        gradient_checkpointing=False
    )

    data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_train_dataset,
        eval_dataset=tokenized_eval_dataset,
        tokenizer=tokenizer,
        data_collator=data_collator,
    )

    print("--- Starting training ---")
    trainer.train()

    print("--- Saving final model ---")
    final_model_path = OUTPUT_DIR / "final_model"
    trainer.save_model(final_model_path)
    tokenizer.save_pretrained(final_model_path)
    print(f"Model saved to {final_model_path}")


if __name__ == "__main__":
    main()
