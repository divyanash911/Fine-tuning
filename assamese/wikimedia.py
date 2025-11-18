from datasets import load_dataset

# Assamese Wikipedia (latest snapshot available: 20231101)
ds = load_dataset("wikimedia/wikipedia", "20231101.as", split="train")

output_file = "wikipedia_as_full.txt"
with open(output_file, "w", encoding="utf-8") as f:
    for i, sample in enumerate(ds):
        text = sample["text"].strip()
        if text:
            f.write(text + "\n")
        if (i + 1) % 1000 == 0:
            print(f"Processed {i+1} articles...")

print(f"✅ Assamese Wikipedia text saved into {output_file}")
def count_tokens(file_path):
    token_count = 0
    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            token_count += len(line.split())
    print(f"Token count: {token_count}")

if __name__ == "__main__":
    count_tokens("wikipedia_as_full.txt")
