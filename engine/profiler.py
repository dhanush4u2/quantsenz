# engine/profiler.py
# Real sensitivity profiling using gradient magnitude.
# We run forward+backward on sample texts and measure
# how much each layer's weights affect the loss.
# High gradient = layer is critical = compress less.

import torch
import numpy as np
from tqdm import tqdm

class SensitivityProfiler:

    def __init__(self, model, tokenizer):
        self.model     = model
        self.tokenizer = tokenizer
        self.scores    = {}
        self.gradients = {}

    def profile(self, sample_texts: list, device="cpu") -> dict:
        print("\nProfiler: measuring layer sensitivity...")
        print("(runs forward+backward pass on sample texts)")

        # Enable gradients temporarily
        self.model.train()
        grad_accum = {}

        for text in tqdm(sample_texts, desc="Profiling layers"):
            # Tokenize — use model's own tokenizer
            inputs = self.tokenizer(
                text,
                return_tensors="pt",
                truncation=True,
                max_length=128,
            ).to(device)

            self.model.zero_grad()

            # Forward pass — labels=input_ids means we compute language model loss
            try:
                outputs = self.model(
                    **inputs,
                    labels=inputs["input_ids"]
                )
                loss = outputs.loss
                loss.backward()

                # Collect gradient magnitude for every parameter
                for name, param in self.model.named_parameters():
                    if param.grad is not None and param.dim() >= 2:
                        mag = param.grad.detach().abs().mean().item()
                        grad_accum[name] = grad_accum.get(name, 0.0) + mag

            except Exception as e:
                print(f"  Warning: skipped sample — {e}")
                continue

        self.model.eval()

        # Average across samples
        n = len(sample_texts)
        for name in grad_accum:
            grad_accum[name] /= n

        self.gradients = grad_accum

        # Normalise to 0.0 → 1.0
        if grad_accum:
            vals    = list(grad_accum.values())
            min_val = min(vals)
            max_val = max(vals)
            rng     = max_val - min_val if max_val != min_val else 1.0
            self.scores = {
                name: round((v - min_val) / rng, 4)
                for name, v in grad_accum.items()
            }

        print(f"  ✓ Scored {len(self.scores)} parameter tensors")
        return self.scores

    def get_layer_scores(self) -> dict:
        """Aggregate param scores → one score per transformer layer"""
        layer_scores = {}
        for name, score in self.scores.items():
            parts = name.split(".")
            layer_key = "other"
            for i, p in enumerate(parts):
                if p == "layers" and i + 1 < len(parts):
                    layer_key = f"layer_{parts[i+1]}"
                    break
            if layer_key not in layer_scores:
                layer_scores[layer_key] = []
            layer_scores[layer_key].append(score)

        return {
            k: round(float(np.mean(v)), 4)
            for k, v in layer_scores.items()
        }

    def print_report(self):
        layer_scores = self.get_layer_scores()
        if not layer_scores:
            print("No scores. Run profile() first.")
            return

        # Use percentiles so we always get a spread of bit-widths
        # regardless of absolute score values
        values = sorted(layer_scores.values())
        n      = len(values)
        p25    = values[n // 4]
        p50    = values[n // 2]
        p75    = values[3 * n // 4]

        print("\n--- Layer Sensitivity Map ---")
        print(f"Thresholds: p25={p25:.4f} p50={p50:.4f} p75={p75:.4f}")
        print(f"{'Layer':<12} {'Score':>6}  {'Bar':<28}  Bits")
        print("─" * 56)
        for name in sorted(layer_scores, key=lambda x: (
                0 if x == "other" else int(x.split("_")[1])
                if x.startswith("layer_") else 99)):
            score = layer_scores[name]
            bar   = "█" * int(score * 26 / max(values)) + \
                    "░" * (26 - int(score * 26 / max(values)))
            bits  = (8 if score >= p75 else
                     6 if score >= p50 else
                     4 if score >= p25 else 3)
            print(f"{name:<12} {score:>6.4f}  {bar}  → {bits}-bit")

    def _score_to_bits(self, score: float, p25: float, p50: float, p75: float) -> int:
        if score >= p75: return 8
        if score >= p50: return 6
        if score >= p25: return 4
        return 3

    def get_percentile_scores(self) -> dict:
        """
        Returns per-parameter scores using percentile ranking.
        Guarantees a spread of bit-widths regardless of absolute values.
        """
        if not self.scores:
            return {}

        items  = sorted(self.scores.items(), key=lambda x: x[1])
        n      = len(items)
        result = {}
        for rank, (name, _) in enumerate(items):
            result[name] = round(rank / max(n - 1, 1), 4)
        return result