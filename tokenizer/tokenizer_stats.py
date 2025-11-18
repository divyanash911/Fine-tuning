import os
import json
import sentencepiece as spm
from tqdm import tqdm

BASE_DIR = "/scratch/hemang.jain/lma/mp-1/mini-project-slm-AryaTopale"

CORPUS_FILES = [
    os.path.join(BASE_DIR, "hindi", "sangraha_hin_verified_stream.jsonl"),
    os.path.join(BASE_DIR, "english", "sangraha_english_verified_stream.jsonl"),
    os.path.join(BASE_DIR, "assamese", "sangraha_assamese_verified_stream.jsonl"),
]

sp = spm.SentencePieceProcessor(model_file="spm_multilang.model")

def check_corpus(path, sp):
    total_chars = 0
    total_tokens = 0
    mismatches = 0
    lines_checked = 0

    with open(path, "r", encoding="utf-8") as f:
        for line in tqdm(f, desc=f"Checking {os.path.basename(path)}"):
            try:
                record = json.loads(line)
                text = record.get("text", "").strip()
            except Exception:
                continue

            if not text:
                continue

            total_chars += len(text)
            ids = sp.encode(text, out_type=int)
            decoded = sp.decode(ids)
            total_tokens += len(ids)
            lines_checked += 1

            if text != decoded:
                mismatches += 1

    compression_ratio = total_chars / total_tokens if total_tokens > 0 else 0
    mismatch_rate = mismatches / lines_checked if lines_checked > 0 else 0
    return lines_checked, total_chars, total_tokens, compression_ratio, mismatch_rate


print("\n--- Tokenizer Validation Report ---\n")
print(f"{'Corpus':<15} {'Lines':<10} {'Chars':<12} {'Tokens':<12} {'Ratio':<10} {'Mismatch%':<10}")
print("-" * 70)

for corpus_file in CORPUS_FILES:
    lines, chars, tokens, ratio, mismatch = check_corpus(corpus_file, sp)
    print(f"{os.path.basename(corpus_file):<15} {lines:<10} {chars:<12} {tokens:<12} {ratio:<10.2f} {mismatch*100:<10.2f}")
