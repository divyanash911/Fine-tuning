import torch
from torch.utils.data import IterableDataset
from transformers import TrainingArguments, Trainer
class ShardDataset(IterableDataset):
    def __init__(self, shard_files, seq_len=2048, shuffle=True):
        self.shard_files = shard_files
        self.seq_len = seq_len
        self.shuffle = shuffle

    def __iter__(self):
        import random
        files = random.sample(self.shard_files, len(self.shard_files)) if self.shuffle else self.shard_files

        for path in files:
            with open(path, "r", encoding="utf-8") as f:
                buffer = []
                for line in f:
                    ids = list(map(int, line.strip().split()))
                    buffer.extend(ids)
                    while len(buffer) >= self.seq_len:
                        chunk = buffer[:self.seq_len]
                        buffer = buffer[self.seq_len:]
                        yield {
                            "input_ids": torch.tensor(chunk, dtype=torch.long),
                            "labels": torch.tensor(chunk, dtype=torch.long)
                        }