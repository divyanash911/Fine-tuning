import sentencepiece as spm
import os
import json
from tqdm import tqdm

# --- Paths ---
BASE_DIR = "/scratch/hemang.jain/lma/mp-1/mini-project-slm-AryaTopale"
CORPUS_FILES = [
    os.path.join(BASE_DIR, "hindi", "sangraha_hin_verified_stream.jsonl"),
    os.path.join(BASE_DIR, "english", "sangraha_english_verified_stream.jsonl"),
    os.path.join(BASE_DIR, "assamese", "sangraha_assamese_verified_stream.jsonl"),
]
COMBINED_CORPUS = os.path.join(BASE_DIR, "combined_corpus.txt")
TOKENIZER_MODEL_PREFIX = os.path.join(BASE_DIR, "tokenizer", "spm_multilang")
STATS_FILE = os.path.join(BASE_DIR, "tokenizer", "spm_multilang_stats.json")
VOCAB_SIZE = 262_144

os.makedirs(os.path.dirname(TOKENIZER_MODEL_PREFIX), exist_ok=True)

# --- Combine JSONL files into a single text file ---
print("Combining all corpora into a single file...")
with open(COMBINED_CORPUS, "w", encoding="utf-8") as outfile:
    total_chars = 0
    for file_path in CORPUS_FILES:
        with open(file_path, "r", encoding="utf-8") as infile:
            for line in infile:
                record = line.strip()
                if record:
                    text = json.loads(record)["text"]
                    text = text.replace("\n", " ")
                    outfile.write(text + "\n")
                    total_chars += len(text)

print(f"Combined corpus created: {COMBINED_CORPUS}")
print(f"Total characters in combined corpus: {total_chars:,}")

# --- Train SentencePiece tokenizer ---
print("Training SentencePiece tokenizer...")
spm.SentencePieceTrainer.Train(
    input=COMBINED_CORPUS,
    model_prefix=TOKENIZER_MODEL_PREFIX,
    vocab_size=VOCAB_SIZE,
    character_coverage=1.0,
    model_type="bpe",
    user_defined_symbols=["<s>", "</s>", "<pad>"]
)

print("Tokenizer training complete!")
print("Model saved at:", TOKENIZER_MODEL_PREFIX + ".model")

# --- Compute compression ratio ---
print("Calculating compression ratio...")
sp = spm.SentencePieceProcessor(model_file=TOKENIZER_MODEL_PREFIX + ".model")
total_tokens = 0

with open(COMBINED_CORPUS, "r", encoding="utf-8") as f:
    for line in tqdm(f, desc="Counting tokens"):
        line = line.strip()
        if line:
            total_tokens += len(sp.encode(line, out_type=int))

compression_ratio = total_chars / total_tokens if total_tokens > 0 else 0
print(f"Total characters: {total_chars:,}")
print(f"Total tokens: {total_tokens:,}")
print(f"Compression ratio (chars per token): {compression_ratio:.4f}")

# --- Save stats to JSON file ---
stats = {
    "total_characters": total_chars,
    "total_tokens": total_tokens,
    "compression_ratio": compression_ratio,
    "vocab_size": VOCAB_SIZE,
    "tokenizer_model": TOKENIZER_MODEL_PREFIX + ".model"
}

with open(STATS_FILE, "w", encoding="utf-8") as f:
    json.dump(stats, f, indent=4)

print(f"Tokenizer stats saved to: {STATS_FILE}")
