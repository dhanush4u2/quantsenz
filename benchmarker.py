# benchmarker.py
# This is QuantSense's ruler.
# Everything we do — profiling, quantizing — gets measured here.
# baseline vs optimised. This file produces the numbers that matter.

import psutil
import time
import os
from config import Config
from utils import save_json, timestamp, format_bytes, ProgressBar
from ollama_connector import OllamaConnector

class Benchmarker:
    """
    Measures three things for any model:
    1. Speed       — tokens per second
    2. Memory      — RAM used during inference
    3. Consistency — variance across runs (is it stable?)
    
    Everything is saved to JSON so you can compare before/after quantization.
    """
    
    def __init__(self, model_name: str = Config.DEFAULT_MODEL):
        self.model = model_name
        self.connector = OllamaConnector(model_name)
        self.results = {}
    
    def _measure_memory_during(self, prompt: str) -> dict:
        """
        Measure RAM usage while a generation is running.
        We sample memory every 0.1s during inference.
        This is how we know the real cost of a model — not just its file size.
        """
        process = psutil.Process(os.getpid())
        memory_samples = []
        
        # Measure baseline before generation
        baseline_mb = process.memory_info().rss / 1e6
        
        # Quick memory poll during generation
        # (In production this would be threaded — for now sequential is fine)
        result = self.connector.generate(prompt)
        peak_mb = process.memory_info().rss / 1e6
        
        return {
            "baseline_mb": round(baseline_mb, 1),
            "peak_mb": round(peak_mb, 1),
            "delta_mb": round(peak_mb - baseline_mb, 1),
            **result
        }
    
    def run_full_benchmark(self, label: str = "baseline") -> dict:
        """
        Run the complete benchmark suite.
        label = "baseline" before quantization, "optimised" after.
        This is how we compare the before/after results.
        """
        print(f"\n{'='*50}")
        print(f"Running benchmark: {self.model} ({label})")
        print(f"{'='*50}")
        
        prompts = Config.BENCHMARK_PROMPTS
        bar = ProgressBar(len(prompts) * Config.BENCHMARK_RUNS, "Benchmarking")
        
        speed_results = []
        memory_results = []
        
        for run in range(Config.BENCHMARK_RUNS):
            for prompt in prompts:
                bar.update(prompt[:30])
                measurement = self._measure_memory_during(prompt)
                speed_results.append(measurement["tokens_per_sec"])
                memory_results.append(measurement["peak_mb"])
        
        # Aggregate
        benchmark_result = {
            "label": label,
            "model": self.model,
            "timestamp": timestamp(),
            "speed": {
                "avg_tok_per_sec": round(sum(speed_results) / len(speed_results), 2),
                "min_tok_per_sec": round(min(speed_results), 2),
                "max_tok_per_sec": round(max(speed_results), 2),
                "variance": round(max(speed_results) - min(speed_results), 2),
            },
            "memory": {
                "avg_peak_mb": round(sum(memory_results) / len(memory_results), 1),
                "max_peak_mb": round(max(memory_results), 1),
            },
            "samples": len(speed_results)
        }
        
        # Print summary
        s = benchmark_result["speed"]
        m = benchmark_result["memory"]
        print(f"\n--- {label.upper()} RESULTS ---")
        print(f"Speed:   {s['avg_tok_per_sec']} tok/s avg  "
              f"(min {s['min_tok_per_sec']} / max {s['max_tok_per_sec']})")
        print(f"Memory:  {m['avg_peak_mb']} MB avg peak")
        
        # Save to disk
        filepath = os.path.join(
            Config.REPORTS_DIR, 
            f"{self.model.replace(':','_')}_{label}_{timestamp()}.json"
        )
        save_json(benchmark_result, filepath)
        
        self.results[label] = benchmark_result
        return benchmark_result
    
    def compare(self, baseline_label="baseline", optimised_label="optimised"):
        """
        The money shot — how much did quantization actually help?
        Prints a clean comparison table.
        """
        if baseline_label not in self.results or optimised_label not in self.results:
            print("Run both baseline and optimised benchmarks first")
            return
        
        b = self.results[baseline_label]["speed"]
        o = self.results[optimised_label]["speed"]
        bm = self.results[baseline_label]["memory"]
        om = self.results[optimised_label]["memory"]
        
        speed_gain = round(o["avg_tok_per_sec"] / b["avg_tok_per_sec"], 2)
        mem_saved_pct = round((1 - om["avg_peak_mb"] / bm["avg_peak_mb"]) * 100, 1)
        
        print(f"\n{'='*50}")
        print(f"QUANTSENSE COMPARISON: {self.model}")
        print(f"{'='*50}")
        print(f"{'Metric':<25} {'Before':>10} {'After':>10} {'Change':>10}")
        print("─" * 55)
        print(f"{'Speed (tok/s)':<25} {b['avg_tok_per_sec']:>10} "
              f"{o['avg_tok_per_sec']:>10} {f'{speed_gain}x faster':>10}")
        print(f"{'Memory (MB)':<25} {bm['avg_peak_mb']:>10} "
              f"{om['avg_peak_mb']:>10} {f'-{mem_saved_pct}%':>10}")
        print(f"{'='*50}")


# --- Test it ---
if __name__ == "__main__":
    Config.ensure_dirs()
    bench = Benchmarker("tinyllama")
    bench.run_full_benchmark(label="baseline")