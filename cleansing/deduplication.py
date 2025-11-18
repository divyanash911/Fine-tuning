import os
import hashlib
import unicodedata
from tqdm import tqdm
from langdetect import detect

input_file = "../english/c4_subset_1b_whitespace.txt"
output_file = "../english/c4_cleaned.txt"

def normalize_text(text):
    return unicodedata.normalize("NFKC", text)

def is_english(text):
    try:
        return detect(text) == "en"
    except:
        return False

def clean_file(input_path, output_path):
    seen = set()
    with open(input_path, "r", encoding="utf-8") as infile, open(output_path, "w", encoding="utf-8") as outfile:
        for line in tqdm(infile, desc="Cleaning lines", unit=" lines"):
            line = line.strip()
            if not line:
                continue
            line = normalize_text(line)
            if len(line.split()) < 3:  
                continue

            if not is_english(line):
                continue

            h = hashlib.md5(line.encode("utf-8")).hexdigest()
            if h in seen:
                continue
            seen.add(h)
            outfile.write(line + "\n")

if __name__ == "__main__":
    clean_file(input_file, output_file)
    print(f"Cleaned data written to {output_file}")
