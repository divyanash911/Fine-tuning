import json
import re
import os
import random
from tqdm import tqdm

# --- Configuration ---
ENGLISH_FILE = '../english/sangraha_english_verified_stream.jsonl'
HINDI_FILE = '../hindi/sangraha_hin_verified_stream.jsonl'
ASSAMESE_FILE = '../assamese/sangraha_assamese_verified_stream.txt'

OUTPUT_DIR = './tokenizer_data'
OUTPUT_FILENAME = 'tokenizer_data.txt'

# Target total sentences for the tokenizer training file
TOTAL_SENTENCES = 100_000_000 

# Language proportions for the 100M sentence subset
PROPORTIONS = {
    'english': 0.50, # 50M
    'hindi':   0.40, # 40M
    'assamese':  0.10  # 10M
}
# --- End of Configuration ---

def clean_text(text):
    """
    Cleans a single string of text.
    """
    if not isinstance(text, str):
        return ""
    text = re.sub(r'https?://\S+|www\.\S+', '', text)
    text = re.sub(r'<.*?>', '', text)
    text = re.sub(r'[^a-zA-Z0-9\u0900-\u097F\s.,!?-]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def load_and_clean_data(filepath, file_type='jsonl', text_key='text'):
    """
    Loads and cleans data from a given file path, reading all lines into memory.
    """
    print(f"Loading and cleaning {filepath}...")
    lines = []
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            for line in tqdm(f, desc=f"Reading {os.path.basename(filepath)}"):
                content = ""
                if file_type == 'jsonl':
                    try:
                        data = json.loads(line)
                        content = data.get(text_key, '')
                    except json.JSONDecodeError:
                        continue
                else: # txt
                    content = line
                
                cleaned_line = clean_text(content)
                if cleaned_line:
                    lines.append(cleaned_line)
    except FileNotFoundError:
        print(f"Error: File not found at {filepath}. Skipping.")
    return lines

def main():
    """
    Main function to generate the tokenizer training data without upsampling.
    """
    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)
        print(f"Created output directory: {OUTPUT_DIR}")

    # Calculate target number of sentences per language
    targets = {lang: int(TOTAL_SENTENCES * prop) for lang, prop in PROPORTIONS.items()}
    
    print("Target sentences per language:")
    for lang, count in targets.items():
        print(f"- {lang.capitalize()}: {count:,}")
    
    # Load all data from all files into memory first
    all_data = {
        'english': load_and_clean_data(ENGLISH_FILE, file_type='jsonl'),
        'hindi': load_and_clean_data(HINDI_FILE, file_type='jsonl'),
        'assamese': load_and_clean_data(ASSAMESE_FILE, file_type='txt')
    }
    
    tokenizer_lines = []

    # Collect data by sampling from the loaded lists
    for lang, target_count in targets.items():
        available_lines = all_data.get(lang)
        if not available_lines:
            print(f"No data found for {lang.capitalize()}, skipping.")
            continue

        num_available = len(available_lines)
        print(f"\nProcessing {lang.capitalize()}: {num_available:,} lines available.")

        if num_available < target_count:
            print(f"Warning: Only {num_available:,} lines available for {lang}, which is less than the target of {target_count:,}. Using all available lines.")
            tokenizer_lines.extend(available_lines)
        else:
            print(f"Randomly sampling {target_count:,} lines from the available {num_available:,}.")
            tokenizer_lines.extend(random.sample(available_lines, target_count))

    print(f"\nTotal lines collected for tokenizer data: {len(tokenizer_lines):,}")

    # Shuffle the final combined list and write to file
    print("Shuffling final dataset...")
    random.shuffle(tokenizer_lines)
    print("Shuffling complete.")

    output_path = os.path.join(OUTPUT_DIR, OUTPUT_FILENAME)
    print(f"Writing data to {output_path}...")
    with open(output_path, 'w', encoding='utf-8') as f:
        for line in tqdm(tokenizer_lines, desc="Writing file"):
            f.write(line + '\n')
            
    print("\n--- Tokenizer Data Preparation Complete ---")
    print(f"A total of {len(tokenizer_lines):,} sentences have been saved to '{output_path}'.")
    print("This file is now ready for tokenizer training.")
    print("-------------------------------------------\n")

if __name__ == '__main__':
    main()

