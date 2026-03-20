# models.py
# The model registry.
# One place that knows what models exist, their sizes, and how to get them.
# This is OOP in practice — a clean Model class + a Registry that manages them.

from dataclasses import dataclass, field
from typing import Optional
import requests
from config import Config

@dataclass
class ModelInfo:
    """Everything QuantSense needs to know about a model"""
    name: str
    size_gb: float
    param_count: str        # e.g. "1.1B"
    quantization: str       # e.g. "Q4_0" — already quantized by Ollama
    architecture: str       # e.g. "llama"
    context_length: int
    ram_required_gb: float
    
    # Will be filled after benchmarking
    baseline_tokens_per_sec: Optional[float] = None
    baseline_perplexity: Optional[float] = None

class ModelRegistry:
    """
    Manages all models available via Ollama.
    Knows which models are good for which use cases.
    
    This is where QuantSense decides what to work with.
    """
    
    # Our recommended models for experimentation
    # Key: ollama model name  Value: why it's interesting for us
    RECOMMENDED = {
        "tinyllama":    "Best for development — fast feedback, tiny size",
        "phi":          "Microsoft's efficient model — great accuracy/size ratio", 
        "qwen2:0.5b":   "Smallest possible — good for extreme compression tests",
        "mistral":      "Larger target — shows quantization impact at scale",
    }
    
    def __init__(self, host: str = Config.OLLAMA_HOST):
        self.host = host
        self._models: dict[str, ModelInfo] = {}
    
    def fetch_available(self) -> list[ModelInfo]:
        """Ask Ollama what models it has installed"""
        try:
            response = requests.get(f"{self.host}/api/tags")
            response.raise_for_status()
            
            models = []
            for m in response.json().get("models", []):
                info = self._parse_model(m)
                self._models[info.name] = info
                models.append(info)
            
            return models
        except requests.ConnectionError:
            raise ConnectionError(
                "Cannot reach Ollama. Is it running?\n"
                "Start it with: ollama serve"
            )
    
    def _parse_model(self, raw: dict) -> ModelInfo:
        """Parse Ollama's raw model data into our clean ModelInfo"""
        details = raw.get("details", {})
        size_bytes = raw.get("size", 0)
        
        return ModelInfo(
            name=raw["name"],
            size_gb=round(size_bytes / 1e9, 2),
            param_count=details.get("parameter_size", "unknown"),
            quantization=details.get("quantization_level", "unknown"),
            architecture=details.get("family", "unknown"),
            context_length=details.get("context_length", 2048),
            ram_required_gb=round((size_bytes / 1e9) * 1.2, 2),
        )
    
    def get(self, name: str) -> ModelInfo:
        if name not in self._models:
            self.fetch_available()
        if name not in self._models:
            raise ValueError(f"Model '{name}' not found. Pull it with: ollama pull {name}")
        return self._models[name]
    
    def print_summary(self):
        """Pretty print all available models"""
        models = self.fetch_available()
        print(f"\n{'Model':<30} {'Size':>8} {'Params':>8} {'Quant':>8}")
        print("─" * 60)
        for m in models:
            tag = " ← recommended" if any(r in m.name for r in self.RECOMMENDED) else ""
            print(f"{m.name:<30} {m.size_gb:>6.1f}GB {m.param_count:>8} {m.quantization:>8}{tag}")


# --- Test it ---
if __name__ == "__main__":
    registry = ModelRegistry()
    registry.print_summary()