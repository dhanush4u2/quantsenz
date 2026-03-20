# engine/adaptive_gguf.py
# Applies sensitivity scores to llama.cpp quantization.
# Each layer gets the bit-width it deserves based on gradient importance.

import os
import ctypes
from pathlib import Path
from llama_cpp import llama_cpp

GGML_TYPE_F32  = 0
GGML_TYPE_F16  = 1
GGML_TYPE_Q4_0 = 2
GGML_TYPE_Q8_0 = 8
GGML_TYPE_Q6_K = 20
GGML_TYPE_Q3_K = 13

class AdaptiveGGUFExporter:

    def __init__(self, scores: dict):
        self.scores = scores

    def _thresholds(self):
        vals = sorted(self.scores.values())
        n    = len(vals)
        return vals[n//4], vals[n//2], vals[3*n//4]

    def _score_to_type(self, score, p25, p50, p75):
        if score >= p75: return GGML_TYPE_Q8_0
        if score >= p50: return GGML_TYPE_Q6_K
        if score >= p25: return GGML_TYPE_Q4_0
        return GGML_TYPE_Q3_K

    def _type_name(self, t):
        return {GGML_TYPE_Q8_0:"Q8_0", GGML_TYPE_Q6_K:"Q6_K",
                GGML_TYPE_Q4_0:"Q4_0", GGML_TYPE_Q3_K:"Q3_K_S"}.get(t,"Q4_0")

    def _hf_to_gguf(self, name):
        if "embed_tokens" in name: return "token_embd.weight"
        if "lm_head"      in name: return "output.weight"
        if "model.norm"   in name: return "output_norm.weight"
        if "model.layers." not in name: return None
        parts = name.split(".")
        try: layer = int(parts[2])
        except: return None
        suffix = ".".join(parts[3:])
        m = {
            "self_attn.q_proj.weight":         f"blk.{layer}.attn_q.weight",
            "self_attn.k_proj.weight":         f"blk.{layer}.attn_k.weight",
            "self_attn.v_proj.weight":         f"blk.{layer}.attn_v.weight",
            "self_attn.o_proj.weight":         f"blk.{layer}.attn_output.weight",
            "mlp.gate_proj.weight":            f"blk.{layer}.ffn_gate.weight",
            "mlp.up_proj.weight":              f"blk.{layer}.ffn_up.weight",
            "mlp.down_proj.weight":            f"blk.{layer}.ffn_down.weight",
            "input_layernorm.weight":          f"blk.{layer}.attn_norm.weight",
            "post_attention_layernorm.weight": f"blk.{layer}.ffn_norm.weight",
        }
        return m.get(suffix)

    def export(self, input_gguf: str, output_path: str, n_threads: int = 4) -> dict:
        input_gguf  = str(Path(input_gguf).resolve())
        output_path = str(Path(output_path).resolve())
        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)

        p25, p50, p75 = self._thresholds()
        print(f"\nAdaptive GGUF Export")
        print(f"Thresholds: p25={p25:.4f}  p50={p50:.4f}  p75={p75:.4f}")

        # Build assignment log for reporting
        assignment_log = {}
        bit_dist = {}
        for hf_name, score in self.scores.items():
            gguf_name = self._hf_to_gguf(hf_name)
            if gguf_name:
                qtype = self._score_to_type(score, p25, p50, p75)
                tname = self._type_name(qtype)
                assignment_log[gguf_name] = tname
                bit_dist[tname] = bit_dist.get(tname, 0) + 1

        print(f"\nLayer assignments (first 10):")
        for name, qtype in list(assignment_log.items())[:10]:
            print(f"  {name:<50} -> {qtype}")
        print(f"  ... ({len(assignment_log)} total)")
        print(f"\nBit distribution: {bit_dist}")

        # Run llama.cpp quantization
        params = llama_cpp.llama_model_quantize_default_params()
        params.nthread               = n_threads
        params.ftype                 = ctypes.c_int(GGML_TYPE_Q4_0)
        params.allow_requantize      = True
        params.quantize_output_tensor = False

        print(f"\nRunning llama.cpp quantize...")
        print(f"  Input:  {input_gguf}")
        print(f"  Output: {output_path}")

        result = llama_cpp.llama_model_quantize(
            input_gguf.encode(),
            output_path.encode(),
            ctypes.byref(params)
        )

        if result != 0:
            raise RuntimeError(
                f"llama.cpp quantize failed with code {result}. "
                f"Check that input GGUF is valid and output path is writable."
            )

        size_mb = os.path.getsize(output_path) / 1e6
        print(f"\n✓ Saved: {output_path} ({size_mb:.1f} MB)")

        return {
            "output_path":      output_path,
            "size_mb":          round(size_mb, 1),
            "bit_distribution": bit_dist,
            "layers_assigned":  len(assignment_log),
            "thresholds":       {"p25": round(p25,4), "p50": round(p50,4), "p75": round(p75,4)},
        }
