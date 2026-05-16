# generate.py
import tiktoken
import torch

# Import your components from the correct local files
from config import DataConfig
from model import GPT, get_device

# 1. Setup the safe target execution hardware backend
device = get_device()
print(f"Running inference on device: {device}")

# 2. Load the trained checkpoint weights
checkpoint_path = "out/ckpt.pt"
checkpoint = torch.load(checkpoint_path, map_location=device)

# 3. Safely reconstruct the configuration mapping
config = DataConfig()
config_source = checkpoint["config"]
config_dict = (
    config_source if isinstance(config_source, dict) else config_source.__dict__
)

for k, v in config_dict.items():
    setattr(config, k, v)

# 4. Instantiate the model and map the weights
model = GPT(config).to(device)
model.load_state_dict(checkpoint["model"])
model.eval()  # Drops dropout layers for stable generation values

# 5. Tokenization setup
enc = tiktoken.get_encoding("gpt2")

# 6. Core Generation Pipeline Execution
prompt = "Machine learning is"
idx = torch.tensor([enc.encode(prompt)], device=device)

print(f"\nPrompt: {prompt}")
print("Generating completion...\n" + "-" * 40)

out = model.generate(
    idx,
    max_new_tokens=200,
    temperature=0.8,
    top_k=50,
)

# Decode and display the final generation output string
print(enc.decode(out[0].tolist()))
print("-" * 40)
