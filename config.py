# config.py
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch


@dataclass
class DataConfig:
    dataset_repo: str = "karpathy/fineweb-edu-100b-shuffle"
    num_shards: int = 12  # one extra shard is reserved for validation
    raw_dir: Path = Path("data/raw")
    train_bin: Path = Path("data/tokens/train.bin")
    val_bin: Path = Path("data/tokens/val.bin")


# config.py (continued)
@dataclass
class GPTConfig:
    context_length: int = 1024
    vocab_size: int = 50257
    n_layers: int = 6
    n_heads: int = 6
    d_model: int = 384
    dropout: float = 0.1


def get_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"
