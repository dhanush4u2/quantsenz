# run.py
# This is where you actually train the model and watch it generate text.
# Run this and you'll see your transformer learn to write Shakespeare.
# It'll be gibberish at first. By the end it'll be recognisable. That moment is everything.

import torch
import urllib.request
import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tokenizer import CharTokenizer
from transformer.transformer import TinyTransformer

# --- Config ---
BATCH_SIZE = 16
BLOCK_SIZE = 64
MAX_ITERS = 3000
EVAL_INTERVAL = 300
LEARNING_RATE = 1e-3
EMBED_SIZE = 64
NUM_HEADS = 4
NUM_LAYERS = 4

def get_data():
    """Download tiny shakespeare if not already there"""
    path = "shakespeare.txt"
    if not os.path.exists(path):
        print("Downloading Shakespeare dataset...")
        url = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
        urllib.request.urlretrieve(url, path)
        print("✓ Downloaded")
    with open(path, 'r') as f:
        return f.read()

def get_batch(data, tokenizer, split="train"):
    """Random batch of sequences for training"""
    n = int(0.9 * len(data))
    d = data[:n] if split == "train" else data[n:]
    encoded = torch.tensor(tokenizer.encode(d), dtype=torch.long)
    
    ix = torch.randint(len(encoded) - BLOCK_SIZE, (BATCH_SIZE,))
    x = torch.stack([encoded[i:i+BLOCK_SIZE] for i in ix])
    y = torch.stack([encoded[i+1:i+BLOCK_SIZE+1] for i in ix])
    return x, y

def main():
    # Load data
    text = get_data()
    tokenizer = CharTokenizer(text)
    
    # Build model
    model = TinyTransformer(
        vocab_size=tokenizer.vocab_size,
        embed_size=EMBED_SIZE,
        num_heads=NUM_HEADS,
        num_layers=NUM_LAYERS,
        block_size=BLOCK_SIZE
    )
    model.count_parameters()
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    
    print(f"\nTraining for {MAX_ITERS} iterations...")
    print("Watch the loss go down. Lower = better.\n")
    
    for step in range(MAX_ITERS):
        xb, yb = get_batch(text, tokenizer, "train")
        logits, loss = model(xb, yb)
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        if step % EVAL_INTERVAL == 0:
            # Quick eval on validation set
            with torch.no_grad():
                xv, yv = get_batch(text, tokenizer, "val")
                _, val_loss = model(xv, yv)
            print(f"Step {step:4d} | train loss {loss.item():.4f} | val loss {val_loss.item():.4f}")
    
    # Generate some text
    print("\n--- GENERATED TEXT ---")
    context = torch.zeros((1,1), dtype=torch.long)
    generated_ids = model.generate(context, max_new_tokens=300)[0].tolist()
    print(tokenizer.decode(generated_ids))
    
    # Save the model
    torch.save(model.state_dict(), "tiny_transformer.pt")
    print("\n✓ Model saved as tiny_transformer.pt")

if __name__ == "__main__":
    main()
# ```

# ---

# ## Your complete directory now looks like:
# ```
# quantsense/
# ├── config.py                    ← settings for everything
# ├── utils.py                     ← helpers (timing, saving, progress bar)
# ├── models.py                    ← model registry + ModelInfo class
# ├── ollama_connector.py          ← talks to Ollama, measures speed
# ├── benchmarker.py               ← full benchmark suite, before/after compare
# │
# ├── week1_transformer/
# │   ├── tokenizer.py             ← text → numbers → text
# │   ├── attention.py             ← self-attention mechanism
# │   ├── transformer.py           ← full assembled model
# │   └── run.py                   ← train + generate Shakespeare
# │
# ├── outputs/                     ← auto-created
# │   └── reports/                 ← benchmark JSON files saved here
# │
# └── requirements.txt