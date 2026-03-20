# engine/exporter.py
# Exports our adaptively quantized model to GGUF format
# so llama.cpp and Ollama can run it at full C++ speed.
#
# We use the official gguf Python library — same one llama.cpp uses.
# Our contribution: we feed it OUR sensitivity-based mixed precision
# instead of uniform quantization.

import torch
import torch.nn as nn
import numpy as np
import os
import struct
from pathlib import Path

try:
    import gguf
    GGUF_AVAILABLE = True
except ImportError:
    GGUF_AVAILABLE = False
    print("Warning: gguf package not installed. Run: pip install gguf")


# GGUF quantization type constants
GGMLType = {
    "F32":  0,
    "F16":  1,
    "Q4_0": 2,
    "Q8_0": 8,
    "Q4_1": 3,
}


class GGUFExporter:
    """
    Exports a quantized TinyLlama model to GGUF format.
    
    The key difference from standard GGUF export:
    We use PER-LAYER bit assignments from our sensitivity profiler
    instead of applying the same quantization to every layer.
    
    Result: a GGUF file Ollama can load and run at full speed,
    with better accuracy than uniform quantization.
    """

    def __init__(self, model, tokenizer, quantizer_log: list):
        self.model         = model
        self.tokenizer     = tokenizer
        self.quantizer_log = {e["name"]: e for e in quantizer_log}

    def export(self, output_path: str, model_name: str = "tinyllama-quantsense"):
        """
        Full GGUF export pipeline.
        Writes a .gguf file Ollama can load directly.
        """
        if not GGUF_AVAILABLE:
            raise RuntimeError("Install gguf: pip install gguf")

        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        print(f"\nExporting to GGUF: {output_path}")
        writer = gguf.GGUFWriter(str(output_path), "llama")

        # ── Write metadata ────────────────────────────────
        self._write_metadata(writer)

        # ── Write tensors ─────────────────────────────────
        total = sum(1 for _ in self.model.named_parameters())
        done  = 0

        for name, param in self.model.named_parameters():
            done += 1
            tensor = param.data.float().numpy()

            # Map HuggingFace parameter names → GGUF tensor names
            gguf_name = self._hf_to_gguf_name(name)
            if gguf_name is None:
                continue

            # Decide quantization type for this tensor
            qtype = self._pick_qtype(name, param)

            print(f"  [{done}/{total}] {gguf_name:<60} → {qtype}")

            if qtype == "F16":
                writer.add_tensor(gguf_name,
                    tensor.astype(np.float16),
                    raw_dtype=gguf.GGMLQuantizationType.F16)

            elif qtype == "Q8_0":
                q8 = self._quantize_q8_0(tensor)
                writer.add_tensor(gguf_name, q8,
                    raw_dtype=gguf.GGMLQuantizationType.Q8_0)

            elif qtype == "Q4_0":
                q4 = self._quantize_q4_0(tensor)
                writer.add_tensor(gguf_name, q4,
                    raw_dtype=gguf.GGMLQuantizationType.Q4_0)

            else:  # F32 fallback
                writer.add_tensor(gguf_name, tensor,
                    raw_dtype=gguf.GGMLQuantizationType.F32)

        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file()
        writer.close()

        size_mb = output_path.stat().st_size / 1e6
        print(f"\n✓ GGUF export complete")
        print(f"  File: {output_path}")
        print(f"  Size: {size_mb:.1f} MB")
        return str(output_path), size_mb

    def _write_metadata(self, writer):
        """Write model architecture metadata Ollama needs"""
        writer.add_string("general.architecture",       "llama")
        writer.add_string("general.name",               "TinyLlama-QuantSense")
        writer.add_string("general.description",
            "TinyLlama 1.1B adaptively quantized by QuantSense")
        writer.add_uint32("llama.context_length",        2048)
        writer.add_uint32("llama.embedding_length",      2048)
        writer.add_uint32("llama.block_count",           22)
        writer.add_uint32("llama.feed_forward_length",   5632)
        writer.add_uint32("llama.rope.dimension_count",  64)
        writer.add_uint32("llama.attention.head_count",  32)
        writer.add_uint32("llama.attention.head_count_kv", 4)
        writer.add_float32("llama.attention.layer_norm_rms_epsilon", 1e-5)
        writer.add_uint32("general.file_type",           GGMLType["Q4_0"])

        # Tokenizer metadata
        writer.add_string("tokenizer.ggml.model", "llama")
        writer.add_uint32("tokenizer.ggml.bos_token_id", 1)
        writer.add_uint32("tokenizer.ggml.eos_token_id", 2)

    def _hf_to_gguf_name(self, hf_name: str) -> str:
        """
        Convert HuggingFace parameter names to GGUF tensor names.
        e.g. model.layers.0.self_attn.q_proj.weight
          →  blk.0.attn_q.weight
        """
        # Token embedding
        if hf_name == "model.embed_tokens.weight":
            return "token_embd.weight"

        # Final norm
        if hf_name == "model.norm.weight":
            return "output_norm.weight"

        # LM head
        if hf_name == "lm_head.weight":
            return "output.weight"

        # Transformer layers
        if "model.layers." in hf_name:
            parts = hf_name.split(".")
            # parts[2] = layer number
            try:
                layer_num = int(parts[2])
            except (IndexError, ValueError):
                return None

            suffix = ".".join(parts[3:])
            name_map = {
                "self_attn.q_proj.weight":          f"blk.{layer_num}.attn_q.weight",
                "self_attn.k_proj.weight":          f"blk.{layer_num}.attn_k.weight",
                "self_attn.v_proj.weight":          f"blk.{layer_num}.attn_v.weight",
                "self_attn.o_proj.weight":          f"blk.{layer_num}.attn_output.weight",
                "mlp.gate_proj.weight":             f"blk.{layer_num}.ffn_gate.weight",
                "mlp.up_proj.weight":               f"blk.{layer_num}.ffn_up.weight",
                "mlp.down_proj.weight":             f"blk.{layer_num}.ffn_down.weight",
                "input_layernorm.weight":           f"blk.{layer_num}.attn_norm.weight",
                "post_attention_layernorm.weight":  f"blk.{layer_num}.ffn_norm.weight",
            }
            return name_map.get(suffix)

        return None

    def _pick_qtype(self, hf_name: str, param: torch.Tensor) -> str:
        """
        Pick GGUF quantization type based on our sensitivity score.
        This is where QuantSense's intelligence feeds into the GGUF file.
        """
        # Always keep 1D tensors (norms, biases) in F32
        if param.dim() < 2:
            return "F32"

        # Always keep embeddings in F16 — very sensitive
        if "embed" in hf_name or "lm_head" in hf_name:
            return "F16"

        # Look up our sensitivity score for this layer
        entry = self.quantizer_log.get(hf_name)
        if entry is None:
            return "Q4_0"  # default

        bits = entry["bits"]
        if bits >= 8:  return "Q8_0"
        if bits >= 4:  return "Q4_0"
        return "Q4_0"   # GGUF doesn't support 3-bit yet — use Q4_0 as floor

    def _quantize_q8_0(self, tensor: np.ndarray) -> np.ndarray:
        """
        Q8_0: symmetric 8-bit quantization in blocks of 32.
        Block format: [scale: float16][32 × int8] = 34 bytes per block
        """
        tensor  = tensor.flatten().astype(np.float32)
        n       = len(tensor)
        # Pad to multiple of 32
        pad     = (32 - n % 32) % 32
        if pad:
            tensor = np.concatenate([tensor, np.zeros(pad)])
        blocks  = tensor.reshape(-1, 32)
        n_blocks = blocks.shape[0]

        # Each block: float16 scale + 32 int8 values
        result  = np.zeros(n_blocks * 34, dtype=np.uint8)

        for i, block in enumerate(blocks):
            scale = np.abs(block).max() / 127.0
            scale = scale if scale > 0 else 1e-8
            q     = np.round(block / scale).clip(-128, 127).astype(np.int8)

            # Pack scale as float16
            scale_bytes = np.float16(scale).tobytes()
            offset      = i * 34
            result[offset:offset+2] = np.frombuffer(scale_bytes, dtype=np.uint8)
            result[offset+2:offset+34] = q.view(np.uint8)

        return result

    def _quantize_q4_0(self, tensor: np.ndarray) -> np.ndarray:
        """
        Q4_0: symmetric 4-bit quantization in blocks of 32.
        Block format: [scale: float16][16 bytes of packed 4-bit values] = 18 bytes
        Two 4-bit values packed per byte.
        """
        tensor   = tensor.flatten().astype(np.float32)
        n        = len(tensor)
        pad      = (32 - n % 32) % 32
        if pad:
            tensor = np.concatenate([tensor, np.zeros(pad)])
        blocks   = tensor.reshape(-1, 32)
        n_blocks = blocks.shape[0]

        result   = np.zeros(n_blocks * 18, dtype=np.uint8)

        for i, block in enumerate(blocks):
            scale = np.abs(block).max() / 7.0
            scale = scale if scale > 0 else 1e-8
            # Quantize to -8..7 range then shift to 0..15 for unsigned storage
            q     = np.round(block / scale).clip(-8, 7).astype(np.int8)
            q_u   = (q + 8).astype(np.uint8)  # shift to 0-15

            # Pack two 4-bit values per byte
            packed = np.zeros(16, dtype=np.uint8)
            for j in range(16):
                packed[j] = q_u[2*j] | (q_u[2*j+1] << 4)

            scale_bytes = np.float16(scale).tobytes()
            offset      = i * 18
            result[offset:offset+2]   = np.frombuffer(scale_bytes, dtype=np.uint8)
            result[offset+2:offset+18] = packed

        return result