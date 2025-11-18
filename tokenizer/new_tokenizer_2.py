import sentencepiece as spm
import os
from tqdm import tqdm

# --- Main Configuration ---

# Path to the 100M sentence data file
INPUT_FILE = os.path.join('../tokenizer/tokenizer_data', 'tokenizer_data.txt')

# Directory for trained tokenizer models
OUTPUT_DIR ='tokenizer_models'

# Base prefix for the model files
MODEL_PREFIX_BASE = 'multilingual_spm'

# Vocabulary size
VOCAB_SIZE = 48000

# Number of sentences to use for training from the input file.
# Training on the full 100M sentences can be very time-consuming. 
# A large subset like 10-20M is often sufficient for a high-quality tokenizer.
# Set to 100_000_000 to use the entire file.
TRAINING_SUBSET_SIZE = 1_000_000

# --- Evaluation Configuration ---

# Number of lines from the input file to use for evaluation
EVALUATION_SAMPLE_SIZE = 100000 

# --- Experiment Configurations ---
# We will train and compare two models based on these settings.
CONFIGURATIONS = [
    {
        "name": "99.95% Coverage",
        "character_coverage": 0.9995,
        "model_prefix": f"{MODEL_PREFIX_BASE}_coverage_9995"
    },
    {
        "name": "99.995% Coverage",
        "character_coverage": 0.99995,
        "model_prefix": f"{MODEL_PREFIX_BASE}_coverage_99995"
    }
]

def train_tokenizer(config):
    """
    Trains a single SentencePiece tokenizer based on a given configuration.
    """
    model_prefix = config["model_prefix"]
    character_coverage = config["character_coverage"]
    model_path = os.path.join(OUTPUT_DIR, model_prefix)

    print(f"\n--- Training Tokenizer: {config['name']} ---")
    
    command = (
        f'--input={INPUT_FILE} '
        f'--model_prefix={model_path} '
        f'--vocab_size={VOCAB_SIZE} '
        f'--model_type=bpe '
        f'--character_coverage={character_coverage} '
        f'--input_sentence_size={TRAINING_SUBSET_SIZE} '
        f'--shuffle_input_sentence=true '
        f'--unk_id=0 '
        f'--bos_id=1 '
        f'--eos_id=2 '
        f'--pad_id=3 '
        f'--user_defined_symbols=<pad>'
    )
    
    spm.SentencePieceTrainer.Train(command)
    print(f"Finished training for {config['name']}.")
    return f"{model_path}.model"

def evaluate_tokenizer(model_path, sample_data):
    """
    Evaluates a trained tokenizer model on a sample of data and returns key metrics.
    """
    print(f"Evaluating tokenizer: {os.path.basename(model_path)}...")
    sp = spm.SentencePieceProcessor()
    sp.load(model_path)
    
    total_tokens = 0
    unknown_tokens = 0
    perfectly_reconstructed = 0
    total_bytes = 0

    for line in tqdm(sample_data, desc="Evaluating samples"):
        encoded_ids = sp.encode_as_ids(line)
        
        # Check for perfect reconstruction
        decoded_line = sp.decode_ids(encoded_ids)
        if line == decoded_line:
            perfectly_reconstructed += 1
            
        # Count tokens and unknowns
        num_tokens = len(encoded_ids)
        total_tokens += num_tokens
        unknown_tokens += encoded_ids.count(sp.unk_id())
        total_bytes += len(line.encode('utf-8'))

    num_samples = len(sample_data)
    results = {
        "Perfectly Reconstructed Samples": perfectly_reconstructed,
        "Reconstruction Accuracy": (perfectly_reconstructed / num_samples) * 100 if num_samples > 0 else 0,
        "Total <unk> Tokens": unknown_tokens,
        "Unknown Tokens (%)": (unknown_tokens / total_tokens) * 100 if total_tokens > 0 else 0,
        "Total Tokens Generated": total_tokens,
        "Avg. Tokens per Sample": total_tokens / num_samples if num_samples > 0 else 0,
        "Avg. Compression Ratio": total_tokens / total_bytes if total_bytes > 0 else 0
    }
    return results

def print_comparison_table(results_all, num_samples):
    """
    Prints a formatted comparison table of the evaluation results.
    """
    headers = ["Metric", "99.95% Coverage", "99.995% Coverage", "Improvement / Notes"]
    
    # Data from the two configs
    res1 = results_all[0]
    res2 = results_all[1]

    def format_improvement(val1, val2, is_percentage=False, higher_is_better=True):
        if val1 is None or val2 is None: return "N/A"
        # Avoid division by zero if the initial value is 0
        if val1 == 0 and val2 != 0: return "New value introduced"
        if val1 == 0 and val2 == 0: return "No change"

        diff = val2 - val1
        sign = "+" if diff >= 0 else ""
        if is_percentage:
            return f"{sign}{diff:+.4f}%"
        
        note = ""
        # Check for more than a 0.1% change to be significant
        if abs(diff) > 0.001 * abs(val1): 
             if (diff > 0 and higher_is_better) or (diff < 0 and not higher_is_better):
                 note = " (Better)"
             elif (diff < 0 and higher_is_better) or (diff > 0 and not higher_is_better):
                 note = " (Worse)"
        
        if isinstance(val1, int):
            return f"{sign}{diff:,}{note}"
        return f"{sign}{diff:,.4f}{note}"

    table_data = [
        ["Perfectly Reconstructed Samples", f"{res1['Perfectly Reconstructed Samples']:,} / {num_samples:,}", f"{res2['Perfectly Reconstructed Samples']:,} / {num_samples:,}", format_improvement(res1['Perfectly Reconstructed Samples'], res2['Perfectly Reconstructed Samples'])],
        ["Reconstruction Accuracy", f"{res1['Reconstruction Accuracy']:.4f}%", f"{res2['Reconstruction Accuracy']:.4f}%", format_improvement(res1['Reconstruction Accuracy'], res2['Reconstruction Accuracy'], is_percentage=True)],
        ["Total <unk> Tokens", f"{res1['Total <unk> Tokens']:,}", f"{res2['Total <unk> Tokens']:,}", format_improvement(res1['Total <unk> Tokens'], res2['Total <unk> Tokens'], higher_is_better=False)],
        ["Unknown Tokens (%)", f"{res1['Unknown Tokens (%)']:.4f}%", f"{res2['Unknown Tokens (%)']:.4f}%", format_improvement(res1['Unknown Tokens (%)'], res2['Unknown Tokens (%)'], is_percentage=True, higher_is_better=False)],
        ["Total Tokens Generated", f"{res1['Total Tokens Generated']:,}", f"{res2['Total Tokens Generated']:,}", format_improvement(res1['Total Tokens Generated'], res2['Total Tokens Generated'], higher_is_better=False)],
        ["Avg. Tokens per Sample", f"{res1['Avg. Tokens per Sample']:.2f}", f"{res2['Avg. Tokens per Sample']:.2f}", format_improvement(res1['Avg. Tokens per Sample'], res2['Avg. Tokens per Sample'], higher_is_better=False)],
        ["Avg. Compression Ratio", f"{res1['Avg. Compression Ratio']:.4f}", f"{res2['Avg. Compression Ratio']:.4f}", format_improvement(res1['Avg. Compression Ratio'], res2['Avg. Compression Ratio'])],
    ]

    # Calculate column widths
    col_widths = [max(len(str(item)) for item in col) for col in zip(headers, *table_data)]

    # Print header
    header_line = " | ".join(header.ljust(width) for header, width in zip(headers, col_widths))
    print("\n" + header_line)
    print("-|-".join("-" * width for width in col_widths))

    # Print rows
    for row in table_data:
        row_line = " | ".join(str(item).ljust(width) for item, width in zip(row, col_widths))
        print(row_line)

    print("\n" + "-" * len(header_line))

def main():
    """
    Main function to run the training and evaluation workflow.
    """
    if not os.path.exists(INPUT_FILE):
        print(f"Error: Input file not found at '{INPUT_FILE}'")
        return

    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)
        print(f"Created output directory: {OUTPUT_DIR}")

    # Load evaluation data once
    print(f"Loading {EVALUATION_SAMPLE_SIZE} lines for evaluation...")
    try:
        with open(INPUT_FILE, 'r', encoding='utf-8') as f:
            sample_data = [next(f).strip() for _ in range(EVALUATION_SAMPLE_SIZE)]
    except StopIteration:
        print("Warning: Evaluation sample size is larger than the file. Using all lines.")
        with open(INPUT_FILE, 'r', encoding='utf-8') as f:
            sample_data = [line.strip() for line in f]
    
    print("Evaluation data loaded.")

    all_results = []
    for config in CONFIGURATIONS:
        model_file_path = train_tokenizer(config)
        results = evaluate_tokenizer(model_file_path, sample_data)
        all_results.append(results)
    
    print("\n--- Tokenizer Evaluation Complete ---")
    print_comparison_table(all_results, len(sample_data))

if __name__ == '__main__':
    main()

