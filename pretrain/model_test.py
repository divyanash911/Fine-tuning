import os
import math
import json
import torch
from datetime import datetime
from datasets import load_dataset
from transformers import AutoModelForCausalLM, LlamaTokenizer

BASE_DIR = "/scratch/hemang.jain/lma/mp-1/mini-project-slm-AryaTopale"
CHECKPOINT_PATH = os.path.join(BASE_DIR, "models", "gemma3-150m-multilingual", "checkpoint-110000")
TOKENIZER_PATH = os.path.join(BASE_DIR, "tokenizer", "tokenizer_models", "multilingual_spm_coverage_99995.model")
VAL_FILE = os.path.join(BASE_DIR, "pretrain", "processed_model_data", "val.txt")
OUTPUT_STATS_FILE = os.path.join(CHECKPOINT_PATH, "eval_results.json")

print("Loading tokenizer and model...")
tokenizer = LlamaTokenizer(vocab_file=TOKENIZER_PATH)
tokenizer.pad_token = "<pad>"
model = AutoModelForCausalLM.from_pretrained(CHECKPOINT_PATH, device_map="auto")

# --- Generation test (English + Hindi) ---
def generate_text(prompt, max_new_tokens=100):
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            top_k=50,
            top_p=0.95
        )
    return tokenizer.decode(output_ids[0], skip_special_tokens=True)

print("\n--- Generation Tests ---")
english_prompt = "The future of artificial intelligence is"
hindi_prompt = "कृत्रिम बुद्धिमत्ता का भविष्य है"

english_gen = generate_text(english_prompt)
hindi_gen = generate_text(hindi_prompt)

print(f"\nEnglish prompt: {english_prompt}")
print("Generated:", english_gen)

print(f"\nHindi prompt: {hindi_prompt}")
print("Generated:", hindi_gen)

# --- Perplexity computation ---
print("\n--- Computing Perplexity on Validation Set ---")
dataset = load_dataset("text", data_files=VAL_FILE, split="train")

# take only first 1000 samples (you can adjust as needed)
subset = dataset.select(range(min(10000, len(dataset))))

def compute_perplexity(batch):
    inputs = tokenizer(batch["text"], return_tensors="pt", truncation=True, max_length=512)
    inputs = {k: v.to(model.device) for k, v in inputs.items()}
    with torch.no_grad():
        outputs = model(**inputs, labels=inputs["input_ids"])
    loss = outputs.loss.item()
    return {"loss": loss, "perplexity": math.exp(loss)}

results = subset.map(compute_perplexity)

losses = results["loss"]
perplexities = results["perplexity"]

mean_loss = sum(losses)/len(losses)
mean_ppl = sum(perplexities)/len(perplexities)

print(f"Mean loss: {mean_loss:.4f}")
print(f"Mean perplexity: {mean_ppl:.4f}")
# --- Save results ---
results_dict = {
    "checkpoint": CHECKPOINT_PATH,
    "timestamp": datetime.now().isoformat(),
    "mean_loss": mean_loss,
    "mean_perplexity": mean_ppl,
    "num_samples": len(subset),
    "english_prompt": english_prompt,
    "english_generation": english_gen,
    "hindi_prompt": hindi_prompt,
    "hindi_generation": hindi_gen
}

with open(OUTPUT_STATS_FILE, "w") as f:
    json.dump(results_dict, f, indent=4, ensure_ascii=False)

print(f"\n✅ Evaluation results saved to {OUTPUT_STATS_FILE}")