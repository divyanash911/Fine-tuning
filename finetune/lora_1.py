import os
import torch
from datasets import load_dataset, concatenate_datasets
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainingArguments,
    Trainer,
    default_data_collator,
    TrainerCallback
)
from peft import LoraConfig, get_peft_model, TaskType
import wandb

BASE_DIR = "/scratch/hemang.jain/lma/mp-1/mini-project-slm-AryaTopale"
CHECKPOINT_PATH = os.path.join(BASE_DIR, "models", "gemma3-150m-multilingual", "checkpoint-110000")
OUTPUT_DIR = os.path.join(BASE_DIR, "models", "gemma3-150m-lora-finetuned")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# --- Initialize WandB ---
wandb.init(project="gemma3-lora-finetune", name="clarification_cqa")

# --- Load tokenizer and model ---
tokenizer = AutoTokenizer.from_pretrained(CHECKPOINT_PATH)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token  # fallback padding

# Auto-distribute model across all GPUs
model = AutoModelForCausalLM.from_pretrained(
    CHECKPOINT_PATH,
    device_map="auto",
    dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
    attn_implementation="eager"
)

# --- LoRA configuration ---
lora_config = LoraConfig(
    r=32,                     # increase rank for more fine-tuning capacity
    lora_alpha=32,             # scale proportionally
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],  # cover full attention
    lora_dropout=0.1,          # slightly higher dropout
    bias="none",
    task_type=TaskType.CAUSAL_LM
)

model = get_peft_model(model, lora_config)
model.print_trainable_parameters()

# --- Load datasets ---
english_dataset = load_dataset(
    "json",
    data_files={"train": os.path.join(BASE_DIR, "finetune/clarification_queries_20k_en_hi.jsonl")},
    split="train"
)
hindi_dataset = load_dataset(
    "json",
    data_files={"train": os.path.join(BASE_DIR, "finetune/clarification_questions_20k_hindi_diverse.jsonl")},
    split="train"
)
dataset = concatenate_datasets([english_dataset, hindi_dataset])

def tokenize_fn(batch):
    input_ids_list = []
    labels_list = []

    for prompt, clarification in zip(batch["prompt"], batch["clarification"]):
        # Encode prompt and clarification separately
        prompt_ids = tokenizer(prompt, add_special_tokens=False).input_ids
        clarification_ids = tokenizer(clarification, add_special_tokens=True).input_ids

        # Combine for input_ids: prompt + clarification
        input_ids = prompt_ids + clarification_ids
        input_ids = input_ids[:512]  # truncate if too long

        # Labels: only compute loss on clarification
        labels = [-100] * len(prompt_ids) + clarification_ids
        labels = labels[:512]

        # Pad to 512
        pad_len = 512 - len(input_ids)
        input_ids += [tokenizer.pad_token_id] * pad_len
        labels += [-100] * pad_len

        input_ids_list.append(input_ids)
        labels_list.append(labels)

    return {"input_ids": input_ids_list, "labels": labels_list}


tokenized_dataset = dataset.map(tokenize_fn, batched=True, remove_columns=dataset.column_names)

# --- Data collator ---
data_collator = default_data_collator

# --- WandB callback ---
class WandBLoggingCallback(TrainerCallback):
    def __init__(self, trainer_ref, eval_dataset=None, eval_steps=500):
        self.trainer_ref = trainer_ref
        self.eval_dataset = eval_dataset
        self.eval_steps = eval_steps

    def on_step_end(self, args, state, control, **kwargs):
        if state.global_step % args.logging_steps == 0:
            logs = {
                "step": state.global_step,
                "loss": state.log_history[-1].get("loss", None) if state.log_history else None,
                "learning_rate": state.log_history[-1].get("learning_rate", None) if state.log_history else None,
                "epoch": state.epoch,
            }
            wandb.log(logs)

        if (
            self.eval_dataset
            and state.global_step % self.eval_steps == 0
            and state.global_step > 0
        ):
            eval_subset = self.eval_dataset.select(range(min(500, len(self.eval_dataset))))
            tokenized_eval = eval_subset.map(tokenize_fn, batched=True, remove_columns=eval_subset.column_names)
            eval_results = self.trainer_ref.evaluate(eval_dataset=tokenized_eval)  # ✅ fixed here
            wandb.log({f"eval_{k}": v for k, v in eval_results.items()})

# --- Training arguments ---
training_args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    per_device_train_batch_size=4,
    gradient_accumulation_steps=4,
    learning_rate=2e-5,
    weight_decay=0.07,
    bf16=torch.cuda.is_bf16_supported(),
    fp16=not torch.cuda.is_bf16_supported(),
    logging_steps=50,
    save_steps=500,
    max_steps=1500,
    save_total_limit=3,
    report_to="wandb",
    max_grad_norm=1.0,
    remove_unused_columns=False
)

# --- Trainer ---
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_dataset,
    tokenizer=tokenizer,
    data_collator=data_collator,
)

trainer.add_callback(WandBLoggingCallback(trainer_ref=trainer, eval_dataset=dataset, eval_steps=500))

# --- Start fine-tuning ---
trainer.train()

# --- Save only LoRA adapters ---
model.save_pretrained(OUTPUT_DIR, safe_serialization=True)
print(f"✅ LoRA adapters saved to {OUTPUT_DIR}")
