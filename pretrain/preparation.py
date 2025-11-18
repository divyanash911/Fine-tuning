import json
import re
import os
import random
from tqdm import tqdm
from collections import defaultdict

# --- File Paths ---
ENGLISH_FILE = '../english/sangraha_english_verified_stream.jsonl'
HINDI_FILE = '../hindi/sangraha_hin_verified_stream.jsonl'
ASSAMESE_FILE = '../assamese/sangraha_assamese_verified_stream.jsonl'

OUTPUT_DIR = 'processed_model_data'

# --- Configuration ---
ASSAMESE_UPSAMPLE_FACTOR = 4
TRAIN_SPLIT = 0.90
VALIDATION_SPLIT = 0.05
# This is the target minimum character length for the combined Awadhi lines.
MIN_AWADHI_PARAGRAPH_LENGTH = 500

def clean_text(text):
    """
    Cleans a single string of text.
    """
    if not isinstance(text, str):
        return ""
    # More robust cleaning to handle various text artifacts
    text = re.sub(r'https?://\S+|www\.\S+', '', text)  # Remove URLs
    text = re.sub(r'<.*?>', '', text)  # Remove HTML tags
    text = re.sub(r'[^a-zA-Z0-9\u0900-\u097F\s.,!?-]', '', text) # Keep alphanumeric, Devanagari, and basic punctuation
    text = re.sub(r'\s+', ' ', text).strip() # Normalize whitespace
    return text

def load_and_clean_data(filepath, file_type='jsonl', text_key='text'):
    """
    Loads and cleans data from a given file path.
    """
    print(f"Processing {filepath}...")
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

def combine_short_lines(lines, min_length):
    """
    Combines a list of short text lines into longer paragraphs.
    """
    print(f"Combining short lines into paragraphs of at least {min_length} characters...")
    combined_lines = []
    current_paragraph = ""
    for line in tqdm(lines, desc="Combining lines"):
        # Add the line and a space to the current paragraph
        current_paragraph += line + " "
        # If the paragraph is long enough, add it to our list and start a new one
        if len(current_paragraph) >= min_length:
            combined_lines.append(current_paragraph.strip())
            current_paragraph = ""
    
    # Don't forget to add the last paragraph if it has content
    if current_paragraph.strip():
        combined_lines.append(current_paragraph.strip())
    
    return combined_lines

def main():
    """
    Main function to run the preprocessing workflow for the model training data.
    """
    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)
        print(f"Created output directory: {OUTPUT_DIR}")

    # Load each language's data
    english_lines = load_and_clean_data(ENGLISH_FILE, file_type='jsonl')
    hindi_lines = load_and_clean_data(HINDI_FILE, file_type='jsonl')
    awadhi_lines = load_and_clean_data(ASSAMESE_FILE, file_type='jsonl')

    # --- NEW: Combine short Awadhi lines into paragraphs ---
    if awadhi_lines:
        print(f"\nOriginal Awadhi lines: {len(awadhi_lines)}")
        awadhi_lines = combine_short_lines(awadhi_lines, min_length=MIN_AWADHI_PARAGRAPH_LENGTH)
        print(f"Combined into {len(awadhi_lines)} longer Awadhi paragraphs.")

    # Upsample Awadhi data
    if awadhi_lines:
        print(f"Upsampling Awadhi data ({ASSAMESE_UPSAMPLE_FACTOR}x)...")
        awadhi_lines = awadhi_lines * ASSAMESE_UPSAMPLE_FACTOR
        print(f"Upsampled Awadhi lines: {len(awadhi_lines)}\n")

    all_data = {
        "English": english_lines,
        "Hindi": hindi_lines,
        "Assamese": awadhi_lines
    }

    train_data, val_data, test_data = [], [], []

    # Split each language individually to maintain proportion
    for lang, lines in all_data.items():
        if not lines:
            print(f"No lines for {lang}, skipping.")
            continue
        
        random.shuffle(lines)
        total_size = len(lines)
        train_end = int(total_size * TRAIN_SPLIT)
        val_end = int(total_size * (TRAIN_SPLIT + VALIDATION_SPLIT))

        train_data.extend(lines[:train_end])
        val_data.extend(lines[train_end:val_end])
        test_data.extend(lines[val_end:])
        print(f"{lang}: {len(lines[:train_end])} train, {len(lines[train_end:val_end])} val, {len(lines[val_end:])} test.")

    # Shuffle the combined datasets
    print("\nShuffling combined train, validation, and test sets...")
    random.shuffle(train_data)
    random.shuffle(val_data)
    random.shuffle(test_data)
    print("Shuffling complete.")
    
    # Write data to files
    def write_to_file(filepath, data):
        print(f"Writing {len(data)} lines to {filepath}...")
        with open(filepath, 'w', encoding='utf-8') as f:
            for line in tqdm(data, desc=f"Writing {os.path.basename(filepath)}"):
                f.write(line + '\n')

    write_to_file(os.path.join(OUTPUT_DIR, 'train.txt'), train_data)
    write_to_file(os.path.join(OUTPUT_DIR, 'val.txt'), val_data)
    write_to_file(os.path.join(OUTPUT_DIR, 'test.txt'), test_data)

    print("\n--- Model Data Preprocessing Complete ---")
    print(f"Total lines processed: {len(train_data) + len(val_data) + len(test_data)}")
    print(f"Training set size:   {len(train_data)} lines")
    print(f"Validation set size: {len(val_data)} lines")
    print(f"Test set size:       {len(test_data)} lines")
    print(f"Output files are in '{OUTPUT_DIR}' directory.")
    print("-----------------------------------------\n")


if __name__ == '__main__':
    main()
