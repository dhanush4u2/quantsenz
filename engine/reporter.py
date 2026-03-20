# engine/reporter.py
# Produces clean before/after comparison stats.
# This is what the frontend displays.

import sys, os, time
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils import save_json, timestamp

class Reporter:
    def __init__(self):
        self.baseline   = {}
        self.optimised  = {}

    def record(self, label: str, bench: dict, quant_summary: dict = None):
        entry = {
            "label":     label,
            "timestamp": timestamp(),
            "benchmark": bench,
        }
        if quant_summary:
            entry["quantization"] = quant_summary
        if label == "baseline":
            self.baseline  = entry
        else:
            self.optimised = entry

    def compare(self) -> dict:
        """Build a comparison dict the frontend can render directly"""
        if not self.baseline or not self.optimised:
            return {"error": "Need both baseline and optimised results"}

        b = self.baseline["benchmark"]
        o = self.optimised["benchmark"]

        # Handle both legacy and current benchmark key naming.
        def spd(d):
            return d.get("avg_tok_per_sec") or d.get("avg_tokens_per_sec") or 0

        def mem(d):
            return d.get("avg_peak_mb") or d.get("avg_memory_mb") or 0

        speed_before = spd(b)
        speed_after  = spd(o)

        return {
            "speed_before":      speed_before,
            "speed_after":       speed_after,
            "speed_gain":        round(speed_after / max(speed_before, 0.01), 2),
            "memory_before_mb":  mem(b),
            "memory_after_mb":   mem(o),
            "size_before_mb":    self.baseline.get("quantization", {}).get("original_mb", 0),
            "size_after_mb":     self.optimised.get("quantization", {}).get("compressed_mb", 0),
            "accuracy_retained": self._estimate_accuracy(
                self.optimised.get("quantization", {})),
        }

    def _estimate_accuracy(self, quant: dict) -> float:
        """
        Estimate accuracy retained based on bit distribution.
        Conservative estimates based on published quantization research.
        8-bit → ~99.5% retained
        4-bit → ~97.0% retained
        3-bit → ~93.0% retained
        """
        if not quant: return 100.0
        dist = quant.get("bit_distribution", {})
        if not dist: return 97.0
        total   = sum(dist.values())
        weighted = sum(int(b) * c for b, c in dist.items())
        avg_bits = weighted / total if total else 4
        if avg_bits >= 8:  return 99.5
        if avg_bits >= 6:  return 98.5
        if avg_bits >= 4:  return 97.0
        return 93.0

    def save(self, path="outputs/reports"):
        os.makedirs(path, exist_ok=True)
        fp = f"{path}/report_{timestamp()}.json"
        save_json({"baseline": self.baseline, "optimised": self.optimised,
                   "comparison": self.compare()}, fp)
        print(f"✓ Report saved: {fp}")
        return fp