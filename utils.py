# utils.py
# Small utility functions. Nothing complex.
# The kind of code that saves you rewriting the same thing in 5 files.

import time
import json
import os
from datetime import datetime

def timestamp():
    """Human readable timestamp for filenames"""
    return datetime.now().strftime("%Y%m%d_%H%M%S")

def save_json(data, filepath):
    """Save any dict as a formatted JSON file"""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with open(filepath, 'w') as f:
        json.dump(data, f, indent=2)
    print(f"✓ Saved: {filepath}")

def load_json(filepath):
    """Load a JSON file back into a dict"""
    with open(filepath, 'r') as f:
        return json.load(f)

def format_bytes(num_bytes):
    """Turn raw bytes into human-readable sizes"""
    for unit in ['B', 'KB', 'MB', 'GB']:
        if num_bytes < 1024:
            return f"{num_bytes:.1f} {unit}"
        num_bytes /= 1024
    return f"{num_bytes:.1f} TB"

def timer(func):
    """Decorator — wrap any function to auto-print how long it took"""
    def wrapper(*args, **kwargs):
        start = time.time()
        result = func(*args, **kwargs)
        elapsed = time.time() - start
        print(f"  [{func.__name__}] took {elapsed:.2f}s")
        return result
    return wrapper

class ProgressBar:
    """Dead simple progress bar — no external libraries"""
    def __init__(self, total, label="Progress"):
        self.total = total
        self.current = 0
        self.label = label
    
    def update(self, step_label=""):
        self.current += 1
        pct = self.current / self.total
        filled = int(pct * 30)
        bar = "█" * filled + "░" * (30 - filled)
        print(f"\r{self.label}: [{bar}] {pct*100:.0f}% {step_label}", 
              end="", flush=True)
        if self.current == self.total:
            print()