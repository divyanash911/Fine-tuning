import os
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, StoppingCriteria, StoppingCriteriaList
from peft import PeftModel

# --- Paths ---
BASE_DIR = "/scratch/hemang.jain/lma/mp-1/mini-project-slm-AryaTopale"
CHECKPOINT_PATH = os.path.join(BASE_DIR, "models", "gemma3-150m-multilingual", "checkpoint-110000")
LORA_ADAPTER_PATH = os.path.join(BASE_DIR, "models", "gemma3-150m-lora-infilling-wiki")

# --- Special tokens ---
MASK_TOKEN = "<mask_span>"
SEP_TOKEN = "<sep_inf>"

# --- Device ---
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# --- Load tokenizer ---
tokenizer = AutoTokenizer.from_pretrained(CHECKPOINT_PATH, use_fast=False)
special_tokens_dict = {"additional_special_tokens": [MASK_TOKEN, SEP_TOKEN]}
tokenizer.add_special_tokens(special_tokens_dict)

base_model = AutoModelForCausalLM.from_pretrained(
    CHECKPOINT_PATH,
    torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
)
base_model.resize_token_embeddings(len(tokenizer))

# --- Load LoRA adapter ---
model = PeftModel.from_pretrained(base_model, LORA_ADAPTER_PATH)
model.eval()
model.to(device)

# --- Stopping criteria to stop after first sentence/question ---
class StopAtPunctuation(StoppingCriteria):
    def __call__(self, input_ids, scores, **kwargs):
        text = tokenizer.decode(input_ids[0], skip_special_tokens=True)
        return any(punct in text for punct in [".", "?"])

# --- Generation function ---
def generate_infill(context_text: str, max_new_tokens=50, temperature=0.2):
    prompt = f"{MASK_TOKEN} {context_text} {SEP_TOKEN}"
    inputs = tokenizer(prompt, return_tensors="pt").to(device)

    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=temperature,
            top_k=30,
            top_p=0.95,
            repetition_penalty=1.5,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
            stopping_criteria=StoppingCriteriaList([StopAtPunctuation()])
        )

    generated_text = tokenizer.decode(output_ids[0], skip_special_tokens=True)
    infilled = generated_text.replace(MASK_TOKEN, "").replace(SEP_TOKEN, "").strip()
    return infilled

# --- Interactive loop ---
print("Task: Generate a single-line infilled text or clarification question.")
print("Type 'exit' to quit.\n")

while True:
    user_prompt = input("Enter your prompt/context: ")
    if user_prompt.lower() == "exit":
        break
    result = generate_infill(user_prompt)
    print("Infilled/Clarification:", result, "\n")
