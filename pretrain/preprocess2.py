import os
import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Union
from dataclasses import dataclass, field
import math

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

import transformers
from transformers import (
    GemmaConfig,
    GemmaForCausalLM,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling,
    get_linear_schedule_with_warmup,
)
from transformers.trainer_utils import get_last_checkpoint

import sentencepiece as spm
from datasets import Dataset as HFDataset
import numpy as np
from tqdm import tqdm
import wandb

# Configuration
BASE_DIR = Path("/scratch/hemang.jain/lma/mp-1/mini-project-slm-AryaTopale")
TOKENIZER_PATH = BASE_DIR / "tokenizer" / "spm_multilang.model"
OUTPUT_DIR = BASE_DIR / "models" / "gemma-3-150m-multilingual"
DATA_FILES = [
    str(BASE_DIR / "hindi" / "sangraha_hin_verified_stream.jsonl"),
    str(BASE_DIR / "english" / "sangraha_english_verified_stream.jsonl"),
    str(BASE_DIR / "assamese" / "sangraha_assamese_verified_stream.jsonl"),
]

# Setup logging
logging.basicConfig(
    format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
    datefmt="%m/%d/%Y %H:%M:%S",
    level=logging.INFO,
)
logger = logging.getLogger(__name__)

@dataclass
class ModelArguments:
    """Arguments pertaining to which model/config/tokenizer we are going to fine-tune from."""
    vocab_size: int = field(default=32000, metadata={"help": "Vocabulary size of the tokenizer"})
    hidden_size: int = field(default=768, metadata={"help": "Hidden size of the model"})
    intermediate_size: int = field(default=3072, metadata={"help": "Intermediate size in feed forward"})
    num_hidden_layers: int = field(default=12, metadata={"help": "Number of hidden layers"})
    num_attention_heads: int = field(default=12, metadata={"help": "Number of attention heads"})
    num_key_value_heads: Optional[int] = field(default=None, metadata={"help": "Number of key value heads"})
    head_dim: int = field(default=64, metadata={"help": "Head dimension"})
    hidden_act: str = field(default="gelu", metadata={"help": "Hidden activation function"})
    max_position_embeddings: int = field(default=2048, metadata={"help": "Maximum sequence length"})
    initializer_range: float = field(default=0.02, metadata={"help": "Initializer range"})
    rms_norm_eps: float = field(default=1e-6, metadata={"help": "RMS norm epsilon"})
    use_cache: bool = field(default=True, metadata={"help": "Whether to use cache"})
    rope_theta: float = field(default=10000.0, metadata={"help": "RoPE theta value"})

@dataclass
class DataArguments:
    """Arguments pertaining to what data we are going to input our model for training."""
    max_seq_length: int = field(default=512, metadata={"help": "Maximum sequence length"})
    preprocessing_num_workers: int = field(default=4, metadata={"help": "Number of preprocessing workers"})
    mlm_probability: float = field(default=0.15, metadata={"help": "Probability for masking tokens"})

class SentencePieceTokenizer:
    """Wrapper for SentencePiece tokenizer to make it compatible with transformers."""
    
    def __init__(self, model_path: str):
        self.sp = spm.SentencePieceProcessor()
        self.sp.load(str(model_path))
        
    def encode(self, text: str, add_special_tokens: bool = True) -> List[int]:
        tokens = self.sp.encode(text, out_type=int)
        if add_special_tokens:
            # Add BOS token (assuming token id 1)
            tokens = [1] + tokens
        return tokens
    
    def decode(self, token_ids: List[int], skip_special_tokens: bool = True) -> str:
        if skip_special_tokens:
            # Remove special tokens (BOS=1, EOS=2, PAD=0)
            token_ids = [t for t in token_ids if t > 2]
        return self.sp.decode(token_ids)
    
    def __call__(self, text: Union[str, List[str]], 
                 max_length: Optional[int] = None,
                 truncation: bool = True,
                 padding: bool = False,
                 return_tensors: Optional[str] = None):
        if isinstance(text, str):
            text = [text]
        
        encoded = []
        for t in text:
            tokens = self.encode(t)
            if truncation and max_length and len(tokens) > max_length:
                tokens = tokens[:max_length]
            encoded.append(tokens)
        
        if padding:
            max_len = max(len(seq) for seq in encoded) if not max_length else max_length
            encoded = [seq + [0] * (max_len - len(seq)) for seq in encoded]
        
        result = {"input_ids": encoded}
        
        if return_tensors == "pt":
            result["input_ids"] = torch.tensor(result["input_ids"])
        
        return result
    
    @property
    def vocab_size(self):
        return self.sp.get_piece_size()
    
    @property
    def pad_token_id(self):
        return 0
    
    @property
    def eos_token_id(self):
        return 2
    
    @property
    def bos_token_id(self):
        return 1

class MultilingualDataset(Dataset):
    """Dataset for multilingual pretraining."""
    
    def __init__(self, data_files: List[str], tokenizer: SentencePieceTokenizer, max_length: int = 512):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.data = []
        
        # Load and combine all data files
        for file_path in data_files:
            logger.info(f"Loading data from {file_path}")
            with open(file_path, 'r', encoding='utf-8') as f:
                for line in tqdm(f, desc=f"Loading {Path(file_path).name}"):
                    try:
                        item = json.loads(line.strip())
                        if 'text' in item and item['text'].strip():
                            self.data.append(item['text'])
                    except json.JSONDecodeError:
                        continue
        
        logger.info(f"Loaded {len(self.data)} texts from {len(data_files)} files")
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        text = self.data[idx]
        
        # Tokenize the text
        tokens = self.tokenizer.encode(text, add_special_tokens=True)
        
        # Truncate if necessary
        if len(tokens) > self.max_length:
            tokens = tokens[:self.max_length]
        
        # Convert to tensor
        input_ids = torch.tensor(tokens, dtype=torch.long)
        
        return {
            "input_ids": input_ids,
            "labels": input_ids.clone()  # For causal LM, labels are the same as input_ids
        }

class DataCollatorForCausalLM:
    """Data collator for causal language modeling."""
    
    def __init__(self, tokenizer: SentencePieceTokenizer, max_length: int = 512):
        self.tokenizer = tokenizer
        self.max_length = max_length
    
    def __call__(self, examples):
        # Pad sequences
        input_ids = [example["input_ids"] for example in examples]
        labels = [example["labels"] for example in examples]
        
        # Pad to the longest sequence in the batch
        input_ids = pad_sequence(input_ids, batch_first=True, padding_value=self.tokenizer.pad_token_id)
        labels = pad_sequence(labels, batch_first=True, padding_value=-100)
        
        # Create attention mask
        attention_mask = (input_ids != self.tokenizer.pad_token_id).long()
        
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels
        }

def create_model_config(model_args: ModelArguments, tokenizer: SentencePieceTokenizer) -> GemmaConfig:
    """Create Gemma model configuration."""
    config = GemmaConfig(
        vocab_size=tokenizer.vocab_size,
        hidden_size=model_args.hidden_size,
        intermediate_size=model_args.intermediate_size,
        num_hidden_layers=model_args.num_hidden_layers,
        num_attention_heads=model_args.num_attention_heads,
        num_key_value_heads=model_args.num_key_value_heads or model_args.num_attention_heads,
        head_dim=model_args.head_dim,
        hidden_act=model_args.hidden_act,
        max_position_embeddings=model_args.max_position_embeddings,
        initializer_range=model_args.initializer_range,
        rms_norm_eps=model_args.rms_norm_eps,
        use_cache=model_args.use_cache,
        rope_theta=model_args.rope_theta,
        attention_bias=False,
        attention_dropout=0.0,
    )
    return config

class GemmaTrainer(Trainer):
    """Custom trainer for Gemma pretraining."""
    
    def compute_loss(self, model, inputs, return_outputs=False):
        """Compute the training loss."""
        labels = inputs.get("labels")
        outputs = model(**inputs)
        
        if labels is not None:
            # Shift so that tokens < n predict n
            shift_logits = outputs.logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            
            # Flatten the tokens
            loss_fct = nn.CrossEntropyLoss()
            shift_logits = shift_logits.view(-1, shift_logits.size(-1))
            shift_labels = shift_labels.view(-1)
            
            # Enable model parallelism
            shift_labels = shift_labels.to(shift_logits.device)
            loss = loss_fct(shift_logits, shift_labels)
        else:
            loss = outputs.loss
        
        return (loss, outputs) if return_outputs else loss

def main():
    # Parse arguments (you can extend this with argparse)
    model_args = ModelArguments()
    data_args = DataArguments()
    
    # Setup directories
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    
    # Initialize tokenizer
    logger.info(f"Loading tokenizer from {TOKENIZER_PATH}")
    tokenizer = SentencePieceTokenizer(TOKENIZER_PATH)
    logger.info(f"Tokenizer vocab size: {tokenizer.vocab_size}")
    
    # Create model configuration
    config = create_model_config(model_args, tokenizer)
    
    # Initialize model
    logger.info("Initializing Gemma model")
    model = GemmaForCausalLM(config)
    
    # Print model size
    num_params = sum(p.numel() for p in model.parameters())
    logger.info(f"Model has {num_params:,} parameters")
    
    # Load dataset
    logger.info("Loading dataset")
    dataset = MultilingualDataset(DATA_FILES, tokenizer, max_length=data_args.max_seq_length)
    
    # Create data collator
    data_collator = DataCollatorForCausalLM(tokenizer, max_length=data_args.max_seq_length)
    
    # Training arguments
    training_args = TrainingArguments(
        output_dir=str(OUTPUT_DIR),
        overwrite_output_dir=True,
        num_train_epochs=3,
        per_device_train_batch_size=8,
        per_device_eval_batch_size=8,
        warmup_steps=1000,
        logging_steps=100,
        save_steps=2000,
        eval_steps=2000,
        evaluation_strategy="steps",
        save_total_limit=3,
        prediction_loss_only=True,
        remove_unused_columns=False,
        dataloader_drop_last=True,
        dataloader_num_workers=data_args.preprocessing_num_workers,
        group_by_length=True,
        length_column_name="length",
        report_to=["wandb"] if "WANDB_PROJECT" in os.environ else [],
        run_name="gemma-3-150m-multilingual",
        logging_first_step=True,
        gradient_checkpointing=True,
        fp16=torch.cuda.is_available(),
        learning_rate=5e-4,
        weight_decay=0.01,
        lr_scheduler_type="cosine",
        save_safetensors=True,
        push_to_hub=False,
    )
    
    # Split dataset (simple train/validation split)
    train_size = int(0.95 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(dataset, [train_size, val_size])
    
    # Initialize trainer
    trainer = GemmaTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        data_collator=data_collator,
        tokenizer=None,  # We'll handle tokenization manually
    )
    
    # Check if there's a checkpoint to resume from
    checkpoint = None
    if training_args.resume_from_checkpoint is not None:
        checkpoint = training_args.resume_from_checkpoint
    elif os.path.isdir(training_args.output_dir):
        checkpoint = get_last_checkpoint(training_args.output_dir)
    
    # Start training
    logger.info("Starting training")
    trainer.train(resume_from_checkpoint=checkpoint)
    
    # Save the final model
    logger.info("Saving final model")
    trainer.save_model()
    
    # Save tokenizer info
    tokenizer_info = {
        "vocab_size": tokenizer.vocab_size,
        "pad_token_id": tokenizer.pad_token_id,
        "eos_token_id": tokenizer.eos_token_id,
        "bos_token_id": tokenizer.bos_token_id,
        "model_path": str(TOKENIZER_PATH),
    }
    
    with open(OUTPUT_DIR / "tokenizer_info.json", "w") as f:
        json.dump(tokenizer_info, f, indent=2)
    
    logger.info("Training completed!")

if __name__ == "__main__":
    main()