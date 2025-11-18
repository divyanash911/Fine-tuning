import os
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

BASE_DIR = "/scratch/hemang.jain/lma/mp-1/mini-project-slm-AryaTopale"
CHECKPOINT_PATH = os.path.join(BASE_DIR, "models", "gemma3-150m-multilingual", "checkpoint-110000")
LORA_ADAPTER_PATH = os.path.join(BASE_DIR, "models", "gemma3-150m-lora-finetuned")

device = "cuda" if torch.cuda.is_available() else "cpu"

# Load tokenizer
tokenizer = AutoTokenizer.from_pretrained(CHECKPOINT_PATH)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

# Load pretrained model and apply LoRA adapters
model = AutoModelForCausalLM.from_pretrained(
    CHECKPOINT_PATH,
    device_map="auto",
    torch_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
)
model = model.from_pretrained(LORA_ADAPTER_PATH, device_map="auto", torch_dtype=model.dtype)
model.eval()

def generate_clarification(prompt: str, max_new_tokens=50):
    # Tokenize input prompt
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    
    # Generate output
    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=0.3,
            top_p=0.95,
            repetition_penalty=1.2,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.pad_token_id
        )
    
    # Decode and clean
    output_text = tokenizer.decode(output_ids[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    # Keep only the first sentence/question
    first_question = output_text.split("?")[0].strip() + "?" if "?" in output_text else output_text.strip()
    return first_question

# Interactive loop
print("Task: Generate a single clarification question.")
print("Type 'exit' to quit.\n")

while True:
    prompt = input("Prompt: ")
    if prompt.lower() == "exit":
        break
    question = generate_clarification(prompt)
    print("Clarification question:", question, "\n")
