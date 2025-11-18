import json
import os
from datasets import load_dataset
from transformers import AutoTokenizer
from tqdm import tqdm

os.environ["CUDA_VISIBLE_DEVICES"] = "0"
BASE_OUTPUT_DIR = "/scratch/hemang.jain/lma/mp-1/mini-project-slm-AryaTopale/assamese"
OUTPUT_FILE = os.path.join(BASE_OUTPUT_DIR, "sangraha_assamese_verified_stream.jsonl")

TOKENIZER_NAME = "google/mt5-base"
TARGET_TOKENS = 3_00_000_000  # 1.2B tokens
WRITE_BUFFER_SIZE = 1000

def main():
    print("--- Starting Assamese Data Collection (Streaming) ---")
    print(f"Tokenizer: {TOKENIZER_NAME}")
    print(f"Output File: {OUTPUT_FILE}")

    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_NAME)

    # Load English split in streaming mode
    dataset = load_dataset(
        "ai4bharat/sangraha",
        "verified",   # config
        split="asm",  # Assamese split
        streaming=True
    )



    token_count = 0
    buffer = []
    pbar = tqdm(total=TARGET_TOKENS, unit="tokens", desc="Processing Assamese")

    os.makedirs(BASE_OUTPUT_DIR, exist_ok=True)

    try:
        with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
            for example in dataset:
                text = example.get("text", "")
                if not text.strip():
                    continue

                num_tokens = len(tokenizer.encode(text, add_special_tokens=False))
                record = {"text": text}
                buffer.append(json.dumps(record, ensure_ascii=False))

                token_count += num_tokens
                pbar.update(num_tokens)

                if len(buffer) >= WRITE_BUFFER_SIZE:
                    f.write("\n".join(buffer) + "\n")
                    f.flush()
                    buffer = []

                if token_count >= TARGET_TOKENS:
                    print("\nTarget token count reached. Stopping.")
                    break

            if buffer:
                f.write("\n".join(buffer) + "\n")

    except KeyboardInterrupt:
        print("\nProcess interrupted by user. Progress saved.")
    finally:
        pbar.close()
        print("\n--- Data Collection Complete ---")
        print(f"Total tokens saved: {token_count:,}")
        print(f"Dataset subset saved to: {OUTPUT_FILE}")

if __name__ == "__main__":
    main()
