from __future__ import annotations

import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"


import math
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import torch

# Import your components from your local files
from config import DataConfig, GPTConfig
from data import get_batch
from model import GPT, get_device

# --- 1. Hyperparameters & Settings ---
total_batch_size = 131_072
micro_batch_size = 4  # Safe for Apple Silicon MPS
max_lr = 5e-4
min_lr = 5e-5
warmup_steps = 200
max_steps = 4_768
weight_decay = 0.1
eval_interval = 200
eval_batches = 20

out_dir = Path("out")
out_dir.mkdir(exist_ok=True)
checkpoint_path = out_dir / "ckpt.pt"

device = get_device()
print(f"Using execution device: {device}")

# --- 2. Model & State Initialization Flow ---
resume_training = checkpoint_path.exists()

if resume_training:
    print(f"Resuming training from checkpoint: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, weights_only=False, map_location=device)
    # Safely handle configuration conversion
    if isinstance(checkpoint["config"], dict):
        config = GPTConfig()
        for k, v in checkpoint["config"].items():
            setattr(config, k, v)
    else:
        config = checkpoint["config"]

    model = GPT(config).to(device)
    model.load_state_dict(checkpoint["model"])

    start_step = checkpoint["step"] + 1
    best_val_loss = checkpoint["best_val_loss"]
else:
    print("Starting a fresh training run.")
    config = GPTConfig()  # Uses defaults from model.py
    model = GPT(config).to(device)
    start_step = 0
    best_val_loss = float("inf")

# Calculate exact gradient accumulation steps required
grad_accum_steps = total_batch_size // (micro_batch_size * config.context_length)
if grad_accum_steps < 1:
    grad_accum_steps = 1

# Speed up training dramatically via compilation if using CUDA
if hasattr(torch, "compile") and device == "cuda":
    print("Compiling model graph via torch.compile()...")
    model = torch.compile(model)

# --- 3. Optimizer Optimization (Parameter Group Splitting) ---
param_dict = {pn: p for pn, p in model.named_parameters() if p.requires_grad}
decay_params = [p for n, p in param_dict.items() if p.dim() >= 2]
nodecay_params = [p for n, p in param_dict.items() if p.dim() < 2]

optim_groups = [
    {"params": decay_params, "weight_decay": weight_decay},
    {"params": nodecay_params, "weight_decay": 0.0},
]

optimizer = torch.optim.AdamW(optim_groups, lr=max_lr, betas=(0.9, 0.95), eps=1e-8)

if resume_training:
    optimizer.load_state_dict(checkpoint["optimizer"])
    del checkpoint  # Free memory allocation

# Set up mixed precision context based on environment rules
if device == "mps":
    ctx = torch.amp.autocast(device_type="cpu", enabled=False)
else:
    ptdtype = (
        torch.bfloat16
        if (device == "cuda" and torch.cuda.is_bf16_supported())
        else torch.float16
    )
    ctx = torch.amp.autocast(device_type="cuda", dtype=ptdtype)


# --- 4. Utilities ---
def get_lr(step: int) -> float:
    if step < warmup_steps:
        return max_lr * (step + 1) / warmup_steps
    if step >= max_steps:
        return min_lr

    decay_ratio = (step - warmup_steps) / (max_steps - warmup_steps)
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return min_lr + coeff * (max_lr - min_lr)


def save_checkpoint(step: int, current_val_loss: float):
    # 🔥 FIXED: Correctly unwrap standard torch.compile() using _orig_mod
    raw_model = model._orig_mod if hasattr(model, "_orig_mod") else model

    config_dict = (
        asdict(config) if hasattr(config, "__dataclass_fields__") else config.__dict__
    )

    torch.save(
        {
            "model": raw_model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "config": config_dict,
            "step": step,
            "best_val_loss": current_val_loss,
        },
        checkpoint_path,
    )
    print(f"💾 Saved checkpoint securely to {checkpoint_path}")


@torch.no_grad()
def estimate_val_loss():
    model.eval()
    vals = torch.zeros(eval_batches)
    for k in range(eval_batches):
        x, y = get_batch(
            "val",
            batch_size=micro_batch_size,
            seq_len=config.context_length,
            device=device,
        )
        with ctx:
            _, loss = model(x, y)
        vals[k] = loss.item()
    model.train()
    return vals.mean().item()


# --- 5. Main Optimization Engine ---
print(
    f"Beginning core loop from step {start_step}. Accumulation steps: {grad_accum_steps}"
)
model.train()

import time

for step in range(start_step, max_steps):
    t0 = time.time()
    lr = get_lr(step)
    for group in optimizer.param_groups:
        group["lr"] = lr

    optimizer.zero_grad(set_to_none=True)
    train_loss = 0.0

    for micro_step in range(grad_accum_steps):
        # Optional real-time heartbeat for peace of mind:
        if micro_step % 16 == 0:
            print(
                f"  [Step {step} | Micro-step {micro_step}/{grad_accum_steps}] Processing tokens...",
                end="\r",
            )

        x, y = get_batch(
            "train",
            batch_size=micro_batch_size,
            seq_len=config.context_length,
            device=device,
        )

        with ctx:
            _, loss = model(x, y)
            loss = loss / grad_accum_steps

        train_loss += loss.item()
        loss.backward()

    # Clip gradients globally
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()

    if "cuda" in device:
        torch.cuda.synchronize()

    t1 = time.time()
    dt = t1 - t0  # Time taken for 1 full step in seconds
    tokens_per_sec = total_batch_size / dt

    # Print a status heartbeat EVERY step instead of waiting for eval_interval
    print(
        f"Step {step:5d} | Train Loss: {train_loss:.4f} | Grad Norm: {norm:.4f} | LR: {lr:.6f} | Step Time: {dt:.2f}s ({tokens_per_sec:.0f} tok/s)"
    )

    # Periodic validation evaluation (keeps the file saving logic intact)
    if step % eval_interval == 0 or step == max_steps - 1:
        val_loss = estimate_val_loss()
        print(f"\n📢 [EVAL] Step {step:5d} | Validation Loss: {val_loss:.4f}\n")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            save_checkpoint(step, best_val_loss)

print("\n🎉 Training run has officially finished!")
