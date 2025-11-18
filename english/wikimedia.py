from datasets import load_dataset

ds = load_dataset("wikimedia/wikipedia", "20231101.en", split="train")
ds_small = ds.train_test_split(test_size=0.2, seed=42)["test"]
output_file = "wikipedia_en_1percent.txt"
with open(output_file, "w", encoding="utf-8") as f:
    for i, sample in enumerate(ds_small):
        text = sample["text"].strip()
        if text:
            f.write(text + "\n")
        if (i + 1) % 1000 == 0:
            print(f"Processed {i+1} articles...")
print(f"✅ 1% Wikipedia text saved into {output_file}")
