from __future__ import annotations
import numpy as np
from pathlib import Path
import pyarrow.parquet as pq
import tiktoken
from huggingface_hub import hf_hub_download, list_repo_files

from config import DataConfig

# --- 1. Downloader Function ---
def download_shards(cfg: DataConfig) -> list[Path]:
    print(f"Checking for files in repo: {cfg.dataset_repo}...")
    files = sorted(
        f for f in list_repo_files(cfg.dataset_repo, repo_type="dataset")
        if f.endswith(".parquet")
    )[: cfg.num_shards]

    if not files:
        print("No .parquet files found or num_shards is set to 0.")
        return []

    print(f"Found {len(files)} shards to download. Saving to {cfg.raw_dir}...")
    cfg.raw_dir.mkdir(parents=True, exist_ok=True)

    local_paths = []
    for i, filename in enumerate(files, 1):
        print(f"[{i}/{len(files)}] Downloading {filename}...")
        path = hf_hub_download(
            repo_id=cfg.dataset_repo,
            repo_type="dataset",
            filename=filename,
            local_dir=cfg.raw_dir,
        )
        local_paths.append(Path(path))

    print("✅ All downloads complete!")
    return local_paths

# --- 2. Parquet Iterator --- (file formatting)
def iter_documents(parquet_path: Path):
    pf = pq.ParquetFile(parquet_path)
    for row_group_idx in range(pf.num_row_groups):
        table = pf.read_row_group(row_group_idx, columns=["text"])
        yield from table.column("text").to_pylist()


# --- 3. Tokenizer & Binary Writer ---
def write_split(shards: list[Path], out_path: Path, enc: tiktoken.Encoding, eot: int):
    print(f"Processing and tokenizing split -> {out_path}...")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    total_docs = 0
    with open(out_path, "wb") as f:
        for shard in shards:
            for text in iter_documents(shard):
                ids = enc.encode_ordinary(text)
                arr = np.array(ids + [eot], dtype=np.uint16)
                f.write(arr.tobytes())
                total_docs += 1

    print(f"✅ Finished writing {total_docs} documents to {out_path}")

# --- 4. Main Execution Block ---
if __name__ == "__main__":
    # Initialize Configuration
    cfg = DataConfig()

    # Step 1: Download data shards first!
    shard_paths = download_shards(cfg)
    if not shard_paths:
        raise ValueError("No shards downloaded. Check your DataConfig setup.")

    # Step 2: Print a sample document from the first shard for inspection
    print("\n--- Inspecting Sample Data ---")
    first_shard = shard_paths[0]
    docs = iter_documents(first_shard)
    try:
        sample = next(docs)
        print("Sample Text (First 500 chars):")
        print(sample[:500])
        print(f"Total chars in sample: {len(sample)}\n")
    except StopIteration:
        print("Warning: First shard appears to be empty.")

    # Step 3: Initialize Tokenizer
    enc = tiktoken.get_encoding("gpt2")
    eot = enc.eot_token

    # Step 4: Split data into Train and Validation sets
    # (Uses all but the last shard for training, and the last shard for validation)
    if len(shard_paths) > 1:
        train_shards = shard_paths[:-1]
        val_shards = shard_paths[-1:]
    else:
        print("⚠️ Only 1 shard found. Reusing it for both train and validation splits.")
        train_shards = shard_paths
        val_shards = shard_paths

    # Step 5: Process, tokenize, and write data to raw binary files
    write_split(train_shards, cfg.train_bin, enc, eot)
    write_split(val_shards, cfg.val_bin, enc, eot)
    print("\n🎉 Data preparation completely finished successfully!")
