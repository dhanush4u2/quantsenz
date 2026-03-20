# engine/quantizer.py
# Three quantization methods we implement ourselves:
#   absmax     — symmetric int8  (high sensitivity layers)
#   zeropoint  — asymmetric int8 (skewed weight distributions)
#   nf4        — 4-bit normalfloat (best quality/compression ratio)

import torch
import torch.nn as nn
import numpy as np
from dataclasses import dataclass, field

# ── Config ────────────────────────────────────────────

@dataclass
class QuantConfig:
    high_sensitivity_bits: int = 8    # top 25% of scores
    mid_sensitivity_bits:  int = 6    # next 25%
    low_sensitivity_bits:  int = 4    # next 25%
    min_sensitivity_bits:  int = 3    # bottom 25%
    strategy:    str = "adaptive"
    uniform_bits: int = 4

# ── Quantization methods ──────────────────────────────

class AbsmaxQuantizer:
    """
    Symmetric int8 quantization.
    scale = max(|weights|) / 127
    Zero stays zero — good for weight matrices centered around zero.
    """
    @staticmethod
    def quantize(tensor: torch.Tensor):
        scale = tensor.abs().max() / 127.0
        scale = scale if scale > 0 else torch.tensor(1e-8)
        q = (tensor / scale).round().clamp(-128, 127).to(torch.int8)
        return q, scale.item()

    @staticmethod
    def dequantize(q: torch.Tensor, scale: float) -> torch.Tensor:
        return q.float() * scale


class ZeroPointQuantizer:
    """
    Asymmetric int8 quantization.
    Maps full [min, max] range to [-128, 127].
    Better when weights are not symmetric around zero.
    """
    @staticmethod
    def quantize(tensor: torch.Tensor):
        t_min = tensor.min().item()
        t_max = tensor.max().item()
        scale = (t_max - t_min) / 255.0
        scale = scale if scale > 0 else 1e-8
        zero_pt = round(-t_min / scale) - 128
        q = ((tensor / scale) + zero_pt).round().clamp(-128, 127).to(torch.int8)
        return q, scale, zero_pt

    @staticmethod
    def dequantize(q: torch.Tensor, scale: float, zero_pt: int) -> torch.Tensor:
        return (q.float() - zero_pt) * scale


class NF4Quantizer:
    """
    4-bit NormalFloat quantization.
    16 values spaced by normal distribution CDF — same method as QLoRA.
    Best quality per bit at 4-bit compression.
    """
    NF4_VALS = torch.tensor([
        -1.0000, -0.6962, -0.5251, -0.3949, -0.2844, -0.1848, -0.0911, 0.0,
         0.0796,  0.1609,  0.2461,  0.3379,  0.4407,  0.5626,  0.7230, 1.0
    ])

    @classmethod
    def quantize(cls, tensor: torch.Tensor):
        # Normalise weights to [-1, 1]
        abs_max = tensor.abs().max()
        scale   = abs_max.item() if abs_max.item() > 0 else 1e-8
        normed  = (tensor / scale).clamp(-1, 1)

        # Find nearest NF4 codebook value for every weight
        vals = cls.NF4_VALS.to(tensor.device)
        # unsqueeze adds a dimension so we can compute distance to all 16 values at once
        dist = (normed.unsqueeze(-1) - vals).abs()
        q    = dist.argmin(dim=-1).to(torch.uint8)  # index 0-15 fits in 4 bits
        return q, scale

    @classmethod
    def dequantize(cls, q: torch.Tensor, scale: float) -> torch.Tensor:
        vals = cls.NF4_VALS.to(q.device)
        return vals[q.long()] * scale

# ── Core algorithm ────────────────────────────────────

class AdaptiveQuantizer:
    """
    QuantSense's core algorithm.
    Assigns different bit-widths per layer based on sensitivity score.
    High score = important layer = keep precise (more bits)
    Low score  = less important  = compress hard (fewer bits)
    """

    def __init__(self, config: QuantConfig = None):
        self.config = config or QuantConfig()
        self.log    = []  # one entry per quantized layer

    def _pick_bits(self, score: float) -> int:
        """Convert a sensitivity score to a bit-width"""
        if self.config.strategy == "uniform":
            return self.config.uniform_bits
        if score > 0.75: return self.config.high_sensitivity_bits
        if score > 0.50: return self.config.mid_sensitivity_bits
        if score > 0.25: return self.config.low_sensitivity_bits
        return self.config.min_sensitivity_bits

    def quantize_layer(self, name: str, param: nn.Parameter,
                       score: float) -> dict:
        """Quantize one parameter tensor. Returns a log entry."""
        bits   = self._pick_bits(score)
        tensor = param.data.float()

        if bits == 8:
            q, scale = AbsmaxQuantizer.quantize(tensor)
            entry = {"name": name, "bits": 8, "method": "absmax",
                     "q": q, "scale": scale, "score": score}

        elif bits == 6:
            # 6-bit: store in int8 but only use 64 levels (-32 to 31)
            abs_max = tensor.abs().max().item()
            scale   = abs_max / 31.0 if abs_max > 0 else 1e-8
            q       = (tensor / scale).round().clamp(-32, 31).to(torch.int8)
            entry   = {"name": name, "bits": 6, "method": "absmax6",
                       "q": q, "scale": scale, "score": score}

        elif bits == 4:
            q, scale = NF4Quantizer.quantize(tensor)
            entry = {"name": name, "bits": 4, "method": "nf4",
                     "q": q, "scale": scale, "score": score}

        else:  # 3-bit: 8 levels (-4 to 3)
            abs_max = tensor.abs().max().item()
            scale   = abs_max / 3.0 if abs_max > 0 else 1e-8
            q       = (tensor / scale).round().clamp(-4, 3).to(torch.int8)
            entry   = {"name": name, "bits": 3, "method": "absmax3",
                       "q": q, "scale": scale, "score": score}

        # Track size savings
        orig_bytes = tensor.nelement() * 4        # float32 = 4 bytes
        comp_bytes = tensor.nelement() * bits / 8  # bits → bytes
        entry["compression_ratio"] = round(orig_bytes / comp_bytes, 2)
        entry["original_mb"]       = round(orig_bytes / 1e6, 3)
        entry["compressed_mb"]     = round(comp_bytes / 1e6, 3)

        self.log.append(entry)
        return entry

    def quantize_model(self, model: nn.Module, scores: dict) -> dict:
        """
        Quantize every parameter in the model.
        Skips 1D tensors (biases, norms) — too small to benefit.
        Returns dict of all quantized entries.
        """
        print("\nQuantizer: compressing layers...")
        quantized = {}

        for name, param in model.named_parameters():
            if param.dim() < 2:
                continue  # skip biases and layer norms

            # Use exact param score, fall back to 0.5 if not profiled
            score = scores.get(name, 0.5)
            quantized[name] = self.quantize_layer(name, param, score)

        return quantized

    def apply_to_model(self, model: nn.Module):
        """
        Write compressed weights back into the model.
        This is what makes inference use quantized weights.
        We dequantize back to float for forward compatibility.
        """
        if not self.log:
            print("Nothing to apply. Run quantize_model() first.")
            return

        print("\nApplying quantized weights to model...")
        params_by_name = dict(model.named_parameters())
        applied = 0

        for entry in self.log:
            name = entry["name"]
            method = entry["method"]
            q = entry["q"]
            scale = entry["scale"]

            param = params_by_name.get(name)
            if param is None:
                continue

            with torch.no_grad():
                if method == "absmax":
                    restored = AbsmaxQuantizer.dequantize(q, scale)
                elif method == "nf4":
                    restored = NF4Quantizer.dequantize(q, scale)
                elif method in ("absmax6", "absmax3"):
                    restored = q.float() * scale
                else:
                    continue

                param.data.copy_(restored.reshape(param.shape).to(param.dtype))
                applied += 1

        print(f"✓ Applied {applied} compressed layers to model")

    def summary(self) -> dict:
        """Print and return compression summary"""
        if not self.log:
            print("Nothing quantized yet.")
            return {}

        total_orig = sum(e["original_mb"]   for e in self.log)
        total_comp = sum(e["compressed_mb"] for e in self.log)
        bits_dist  = {}
        for e in self.log:
            bits_dist[e["bits"]] = bits_dist.get(e["bits"], 0) + 1

        print("\n--- Quantization Summary ---")
        print(f"Layers compressed : {len(self.log)}")
        print(f"Original size     : {total_orig:.1f} MB")
        print(f"Compressed size   : {total_comp:.1f} MB")
        print(f"Size reduction    : {(1 - total_comp/total_orig)*100:.1f}%")
        print(f"Compression ratio : {total_orig/total_comp:.2f}x")
        print(f"\nBit-width distribution:")
        for bits in sorted(bits_dist):
            bar = "█" * bits_dist[bits]
            print(f"  {bits}-bit: {bar} ({bits_dist[bits]} layers)")

        return {
            "layers":          len(self.log),
            "original_mb":     round(total_orig, 1),
            "compressed_mb":   round(total_comp, 1),
            "reduction_pct":   round((1 - total_comp/total_orig)*100, 1),
            "ratio":           round(total_orig/total_comp, 2),
            "bit_distribution": bits_dist,
        }

    def save_compressed(self, path: str) -> float:
        """
        Save real compressed weights to disk as pickle.
        Stores int8/uint8 arrays + scales — NOT float.
        This is the actual compressed file, not a float write-back.
        """
        import pickle, os
        os.makedirs(os.path.dirname(path) if os.path.dirname(path) else ".",
                    exist_ok=True)

        save_data = []
        for entry in self.log:
            save_data.append({
                "name":   entry["name"],
                "bits":   entry["bits"],
                "method": entry["method"],
                "q":      entry["q"].cpu().numpy(),
                "scale":  entry["scale"],
                "score":  entry["score"],
            })

        payload = {
            "entries":       save_data,
            "original_mb":   round(sum(e["original_mb"]   for e in self.log), 1),
            "compressed_mb": round(sum(e["compressed_mb"] for e in self.log), 1),
            "reduction_pct": round(
                (1 - sum(e["compressed_mb"] for e in self.log) /
                     max(sum(e["original_mb"] for e in self.log), 1)) * 100, 1),
        }

        with open(path, "wb") as f:
            pickle.dump(payload, f)

        size_mb = os.path.getsize(path) / 1e6
        print(f"✓ Compressed weights saved → {path} ({size_mb:.1f} MB on disk)")
        return size_mb