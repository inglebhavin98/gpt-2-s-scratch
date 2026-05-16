# data.py
import struct
from pathlib import Path

import torch

from config import DataConfig

cfg = DataConfig()

# Get file sizes in tokens (each token is uint16 = 2 bytes)
train_len = Path(cfg.train_bin).stat().st_size // 2
val_len = Path(cfg.val_bin).stat().st_size // 2


def get_batch(split: str, batch_size: int, seq_len: int, device: str):
    file_path = cfg.train_bin if split == "train" else cfg.val_bin
    max_tokens = train_len if split == "train" else val_len

    # Calculate upper safety bounds
    high = max_tokens - seq_len - 1
    starts = torch.randint(0, high, (batch_size,)).tolist()

    x_list, y_list = [], []

    # Open the file as a raw binary stream to bypass memory-map locks
    with open(file_path, "rb") as f:
        for start_idx in starts:
            # 1 token = 2 bytes, so seek directly to start index position
            f.seek(start_idx * 2)

            # Read enough bytes for the sequence plus the shifted target token
            bytes_to_read = (seq_len + 1) * 2
            chunk = f.read(bytes_to_read)

            # Unpack binary bytes into a standard Python integer tuple ('H' = uint16)
            tokens = struct.unpack(f"{seq_len + 1}H", chunk)

            x_list.append(list(tokens[:seq_len]))
            y_list.append(list(tokens[1 : 1 + seq_len]))

    # Convert pure Python lists into standard torch long tensors directly
    x = torch.tensor(x_list, dtype=torch.long)
    y = torch.tensor(y_list, dtype=torch.long)

    return x.to(device), y.to(device)
