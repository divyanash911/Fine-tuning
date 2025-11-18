import gzip
from datasets import load_dataset
from tqdm import tqdm

output_path = "c4_hi_subset_900m_whitespace.txt.gz"
target_tokens = 900_000_000  # 900 million tokens for Hindi
total_tokens = 0

# Load the Hindi subset (hi) from the multilingual C4 dataset
dataset = load_dataset("allenai/c4", "hi", split="train", streaming=True)

buffer = []
buffer_size = 10_000  # number of documents per write batch

with gzip.open(output_path, "wt", encoding="utf-8") as f_out:
    for example in tqdm(dataset, desc="Extracting Hindi"):
        text = example.get("text", "").strip()
        if not text:
            continue

        buffer.append(text)

        if len(buffer) >= buffer_size:
            num_tokens = sum(len(t.split()) for t in buffer)  # whitespace tokenization
            total_tokens += num_tokens
            f_out.write("\n\n".join(buffer) + "\n\n")
            buffer = []

            if total_tokens >= target_tokens:
                break

    if buffer and total_tokens < target_tokens:
        num_tokens = sum(len(t.split()) for t in buffer)
        total_tokens += num_tokens
        f_out.write("\n\n".join(buffer) + "\n\n")

print(f"✅ Extraction complete. Saved to {output_path}")
print(f"Total whitespace tokens collected: {total_tokens:,}")
