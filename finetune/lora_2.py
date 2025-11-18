import os
import random
import torch
from datasets import load_dataset, concatenate_datasets
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainingArguments,
    Trainer,
    DataCollatorWithPadding,
    TrainerCallback
)
from peft import LoraConfig, get_peft_model, TaskType
import wandb

# -------------------- Paths --------------------
BASE_DIR = "/scratch/hemang.jain/lma/mp-1/mini-project-slm-AryaTopale"
CHECKPOINT_PATH = os.path.join(BASE_DIR, "models", "gemma3-150m-multilingual", "checkpoint-110000")
OUTPUT_DIR = os.path.join(BASE_DIR, "models", "gemma3-150m-lora-infilling-wiki")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# -------------------- WandB --------------------
wandb.init(project="gemma3-lora-infilling", name="infilling_wiki")

# -------------------- Tokenizer --------------------
tokenizer = AutoTokenizer.from_pretrained(CHECKPOINT_PATH, use_fast=True)
if tokenizer.pad_token is None:
    tokenizer.add_special_tokens({"pad_token": "<pad>"})
tokenizer.add_special_tokens({"additional_special_tokens": ["<mask_span>", "<sep_inf>"]})
MASK_TOKEN = "<mask_span>"
SEP_TOKEN = "<sep_inf>"

# -------------------- Model --------------------
device = torch.device("cuda:1" if torch.cuda.is_available() else "cpu")
model = AutoModelForCausalLM.from_pretrained(
    CHECKPOINT_PATH,
    torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32
)
# Resize embeddings BEFORE LoRA
model.resize_token_embeddings(len(tokenizer), mean_resizing=True)

# -------------------- LoRA configuration --------------------
lora_config = LoraConfig(
    r=16,
    lora_alpha=16,
    target_modules=["q_proj", "v_proj"],
    lora_dropout=0.05,
    bias="none",
    task_type=TaskType.CAUSAL_LM
)
model = get_peft_model(model, lora_config)
model.print_trainable_parameters()
model.to(device)

# -------------------- Load small datasets --------------------
NUM_TOTAL_WT2 = 30000
NUM_TOTAL_WT103 = 50000
wt2 = load_dataset("wikitext", "wikitext-2-raw-v1", split=f"train[:{NUM_TOTAL_WT2}]")
wt103 = load_dataset("wikitext", "wikitext-103-raw-v1", split=f"train[:{NUM_TOTAL_WT103}]")
dataset = concatenate_datasets([wt2, wt103])

# Train/validation split
NUM_VAL = 1000
train_ds = dataset.select(range(len(dataset) - NUM_VAL))
val_ds = dataset.select(range(len(dataset) - NUM_VAL, len(dataset)))

# -------------------- Infilling preprocessing --------------------
MAX_LENGTH = 512
MIN_SPAN = 3
MAX_SPAN = 60

def make_infilling_example(example):
    text = example.get("text", "").strip()
    if not text:
        return {"input_ids": [], "labels": []}
    words = text.split()
    n = len(words)
    if n <= MIN_SPAN:
        target_words = words
        context_words = [MASK_TOKEN]
    else:
        span_len = random.randint(MIN_SPAN, min(MAX_SPAN, max(MIN_SPAN, n // 4)))
        start = random.randint(0, max(0, n - span_len))
        target_words = words[start:start + span_len]
        context_words = words[:start] + [MASK_TOKEN] + words[start + span_len:]

    context = " ".join(context_words).strip()
    target = " ".join(target_words).strip()
    combined = context + " " + SEP_TOKEN + " " + target

    tokenized = tokenizer(
        combined,
        truncation=True,
        max_length=MAX_LENGTH,
        padding="max_length",
        return_attention_mask=False,
    )
    input_ids = tokenized["input_ids"]

    # Mask context in labels
    ctx_tokenized = tokenizer(context + " " + SEP_TOKEN, truncation=True, max_length=MAX_LENGTH, return_attention_mask=False)
    ctx_len = len(ctx_tokenized["input_ids"])
    labels = [-100] * ctx_len
    target_tokenized = tokenizer(target, truncation=True, max_length=MAX_LENGTH - ctx_len, return_attention_mask=False)
    labels += target_tokenized["input_ids"]
    if len(labels) < len(input_ids):
        labels += [-100] * (len(input_ids) - len(labels))
    else:
        labels = labels[:len(input_ids)]

    return {"input_ids": input_ids, "labels": labels}

def prepare_dataset(ds):
    out = ds.map(make_infilling_example, remove_columns=ds.column_names)
    out = out.filter(lambda ex: len(ex["input_ids"]) > 0)
    return out

train_tokenized = prepare_dataset(train_ds)
val_tokenized = prepare_dataset(val_ds)

data_collator = DataCollatorWithPadding(tokenizer=tokenizer, padding="longest", return_tensors="pt")

# -------------------- WandB callback --------------------
class WandBLoggingCallback(TrainerCallback):
    def __init__(self, trainer_ref):
        self.trainer_ref = trainer_ref
    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs:
            wandb.log(logs)

# -------------------- Training arguments --------------------
training_args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    per_device_train_batch_size=2,
    gradient_accumulation_steps=8,
    learning_rate=2e-5,
    weight_decay=0.01,
    fp16=torch.cuda.is_available(),
    logging_steps=50,
    save_steps=500,
    max_steps=5000,
    save_total_limit=3,
    report_to="wandb",
    max_grad_norm=1.0,
    logging_first_step=True,
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_tokenized,
    eval_dataset=val_tokenized,
    tokenizer=tokenizer,
    data_collator=data_collator,
)
trainer.add_callback(WandBLoggingCallback(trainer_ref=trainer))

# -------------------- Train --------------------
trainer.train()
model.save_pretrained(OUTPUT_DIR)
print(f"LoRA adapters & model saved to {OUTPUT_DIR}")

# -------------------- Infilling generation --------------------
def generate_infilling(model, tokenizer, prompt, max_new_tokens=50, temperature=0.7):
    input_text = prompt + " " + SEP_TOKEN
    input_ids = tokenizer(input_text, return_tensors="pt").input_ids.to(model.device)

    with torch.no_grad():
        outputs = model.generate(
            input_ids=input_ids,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            do_sample=True,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )

    generated = tokenizer.decode(outputs[0], skip_special_tokens=True)
    infilled = generated.split(SEP_TOKEN)[-1].strip()
    return infilled

# Example
prompt = "The capital of France is " + MASK_TOKEN + "."
print("Prompt:", prompt)
print("Infilled:", generate_infilling(model, tokenizer, prompt))
