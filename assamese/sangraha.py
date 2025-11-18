import gzip
import re
from datasets import load_dataset
from tqdm import tqdm

output_path = "sangraha_asm_Beng_cleaned.txt.gz"
dataset = load_dataset("ai4bharat/sangraha", "synthetic", split="asm_Beng", streaming=True)

def clean_text(text: str) -> str:
    text = re.sub(r"http\S+|www\S+", "", text)  
    text = re.sub(r"<.*?>", "", text)            
    text = re.sub(r"[^ঀ-৿a-zA-Z0-9\s.,!?'\"]+", " ", text)
    text = re.sub(r"\s+", " ", text)            
    return text.strip()

with gzip.open(output_path, "wt", encoding="utf-8") as f_out:
    for i, example in enumerate(tqdm(dataset, desc="Extracting + Cleaning Sangraha")):
        text = example.get("text", "").strip()
        if not text:
            continue

        cleaned = clean_text(text)
        if not cleaned:
            continue

        f_out.write(cleaned + "\n")
        if i % 10000 == 0 and i > 0: 
            print(f"Written {i:,} rows")

print(f"✅ Extraction + Cleaning complete. Saved to {output_path}")
