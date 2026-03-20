# ollama_connector.py — updated to use config + utils
import requests
import time
from config import Config
from utils import timer

class OllamaConnector:
    def __init__(self, model_name: str = Config.DEFAULT_MODEL):
        self.model = model_name
        self.host = Config.OLLAMA_HOST
        self.generate_url = f"{self.host}/api/generate"
        self.show_url = f"{self.host}/api/show"
    
    def check_connection(self) -> bool:
        try:
            r = requests.get(f"{self.host}/api/tags")
            print(f"✓ Ollama running — {len(r.json()['models'])} model(s) installed")
            return True
        except requests.ConnectionError:
            print("✗ Ollama not running. Run: ollama serve")
            return False
    
    def generate(self, prompt: str) -> dict:
        payload = {"model": self.model, "prompt": prompt, "stream": False}
        start = time.time()
        r = requests.post(self.generate_url, json=payload)
        r.raise_for_status()
        data = r.json()
        elapsed = time.time() - start
        
        eval_count = data.get("eval_count", 0)
        eval_duration_ns = data.get("eval_duration", 1)
        
        return {
            "response": data.get("response", ""),
            "tokens_generated": eval_count,
            "tokens_per_sec": round(eval_count / (eval_duration_ns / 1e9), 2),
            "total_time_sec": round(elapsed, 2),
            "model": self.model
        }
    
    @timer
    def benchmark(self, prompts: list = None, runs: int = Config.BENCHMARK_RUNS) -> dict:
        prompts = prompts or Config.BENCHMARK_PROMPTS
        all_speeds = []
        
        print(f"\nBenchmarking {self.model} ({runs} runs × {len(prompts)} prompts)")
        for i in range(runs):
            for prompt in prompts:
                result = self.generate(prompt)
                all_speeds.append(result["tokens_per_sec"])
                print(f"  run {i+1} | {result['tokens_per_sec']:.1f} tok/s | {prompt[:40]}...")
        
        return {
            "model": self.model,
            "avg_tokens_per_sec": round(sum(all_speeds) / len(all_speeds), 2),
            "min_tokens_per_sec": round(min(all_speeds), 2),
            "max_tokens_per_sec": round(max(all_speeds), 2),
            "total_samples": len(all_speeds)
        }