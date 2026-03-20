# config.py
# Single source of truth for all settings.
# Change something here, it changes everywhere.

import os

class Config:
    # Ollama settings
    OLLAMA_HOST = "http://localhost:11434"
    DEFAULT_MODEL = "tinyllama"
    
    # Benchmark settings
    BENCHMARK_RUNS = 3
    BENCHMARK_PROMPTS = [
        "What is the capital of France?",
        "Explain gravity in one sentence.",
        "Write a haiku about computers."
    ]
    
    # Quantization targets
    QUANT_LEVELS = {
        "aggressive": {"default_bits": 3, "critical_bits": 6},
        "balanced":   {"default_bits": 4, "critical_bits": 8},
        "safe":       {"default_bits": 6, "critical_bits": 8},
    }
    
    # Output paths
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
    REPORTS_DIR = os.path.join(OUTPUT_DIR, "reports")
    
    @staticmethod
    def ensure_dirs():
        os.makedirs(Config.OUTPUT_DIR, exist_ok=True)
        os.makedirs(Config.REPORTS_DIR, exist_ok=True)
        print(f"✓ Output dirs ready at {Config.OUTPUT_DIR}")