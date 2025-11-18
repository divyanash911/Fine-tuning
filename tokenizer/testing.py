import random
from pathlib import Path
import sentencepiece as spm
import json


BASE_DIR = Path("/scratch/hemang.jain/lma/mp-1/mini-project-slm-AryaTopale")
TOKENIZER_PATH = BASE_DIR / "tokenizer" / "spm_multilang.model"
OUTPUT_DIR = BASE_DIR / "models" / "gemma-3-150m-multilingual"
DATA_FILES = [
    str(BASE_DIR / "hindi" / "sangraha_hin_verified_stream.jsonl"),
    str(BASE_DIR / "english" / "sangraha_english_verified_stream.jsonl"),
    str(BASE_DIR / "assamese" / "sangraha_assamese_verified_stream.jsonl"),
]

sp = spm.SentencePieceProcessor(model_file=str(TOKENIZER_PATH))

bad_examples = []
with open(DATA_FILES[0], "r", encoding="utf-8") as f:
    for line in f:
        record = json.loads(line)
        text = record.get("text", "").strip()
        if not text:
            continue
        ids = sp.encode(text, out_type=int)
        decoded = sp.decode(ids)
        if text != decoded:
            bad_examples.append((text[:200], decoded[:200]))
        if len(bad_examples) >= 5:
            break

for i, (orig, dec) in enumerate(bad_examples, 1):
    print(f"\n--- Example {i} ---")
    print("ORIG:", orig)
    print("DECO:", dec)
