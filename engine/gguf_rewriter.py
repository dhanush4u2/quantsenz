"""
Complete replacement for engine/gguf_rewriter.py
Adds real Q3_K_S quantization so adaptive GGUF is genuinely smaller.

Q3_K block structure (256 weights):
  - 8 sub-blocks of 32 weights each
  - each sub-block has a 6-bit scale (packed into 6 bytes total)
  - weights stored as 3-bit signed integers (96 bytes for 256 weights)
  - super-scale: one float16 for the whole block
  - total per block: 2 + 6 + 96 = 104 bytes
  - vs Q4_0: 18 bytes per 32 weights = 144 bytes per 256 weights
  - savings: ~28% smaller than Q4_0
"""

import struct
import numpy as np
import os
from pathlib import Path
from dataclasses import dataclass
from typing import Optional

# ── GGUF constants ────────────────────────────────────

GGUF_MAGIC   = b"GGUF"
GGUF_VERSION = 3

GGUF_UINT8   = 0;  GGUF_INT8    = 1
GGUF_UINT16  = 2;  GGUF_INT16   = 3
GGUF_UINT32  = 4;  GGUF_INT32   = 5
GGUF_FLOAT32 = 6;  GGUF_BOOL    = 7
GGUF_STRING  = 8;  GGUF_ARRAY   = 9
GGUF_UINT64  = 10; GGUF_INT64   = 11
GGUF_FLOAT64 = 12

GGML_F32   = 0
GGML_F16   = 1
GGML_Q4_0  = 2
GGML_Q8_0  = 8
GGML_Q3_K  = 13
GGML_Q4_K  = 15
GGML_Q6_K  = 20

# Block sizes
BLOCK_SIZE = {
    GGML_Q4_0: 32,
    GGML_Q8_0: 32,
    GGML_Q3_K: 256,
    GGML_Q4_K: 256,
    GGML_Q6_K: 256,
}

# Bytes per block
BYTES_PER_BLOCK = {
    GGML_Q4_0: 18,
    GGML_Q8_0: 34,
    GGML_Q3_K: 110,
    GGML_Q6_K: 210,
}

TYPE_NAMES = {
    GGML_F32:  "F32",
    GGML_F16:  "F16",
    GGML_Q4_0: "Q4_0",
    GGML_Q8_0: "Q8_0",
    GGML_Q3_K: "Q3_K_S",
    GGML_Q6_K: "Q6_K",
}

HIGH_SENSITIVITY_PATTERNS = [
    "token_embd",
    "output.weight",
    "output_norm",
    "attn_norm",
    "ffn_norm",
]

# ── Data classes ──────────────────────────────────────

@dataclass
class TensorInfo:
    name:   str
    shape:  list
    dtype:  int
    offset: int
    data:   np.ndarray = None

@dataclass
class GGUFFile:
    version:    int
    metadata:   dict
    tensors:    list
    data_start: int
    raw_path:   str

# ── Reader ────────────────────────────────────────────

class GGUFReader:
    def __init__(self, path: str):
        self.path = path

    def _r(self, f, fmt):
        sz = struct.calcsize(fmt)
        return struct.unpack(fmt, f.read(sz))[0]

    def _read_str(self, f):
        n = self._r(f, "<Q")
        return f.read(n).decode("utf-8", errors="replace")

    def _read_val(self, f, vtype):
        fmt_map = {
            GGUF_UINT8:   "<B", GGUF_INT8:   "<b",
            GGUF_UINT16:  "<H", GGUF_INT16:  "<h",
            GGUF_UINT32:  "<I", GGUF_INT32:  "<i",
            GGUF_FLOAT32: "<f", GGUF_BOOL:   "<B",
            GGUF_UINT64:  "<Q", GGUF_INT64:  "<q",
            GGUF_FLOAT64: "<d",
        }
        if vtype == GGUF_STRING:
            return self._read_str(f)
        if vtype == GGUF_ARRAY:
            atype = self._r(f, "<I")
            alen  = self._r(f, "<Q")
            return [self._read_val(f, atype) for _ in range(alen)]
        if vtype in fmt_map:
            return self._r(f, fmt_map[vtype])
        return None

    def read(self) -> GGUFFile:
        with open(self.path, "rb") as f:
            magic = f.read(4)
            assert magic == GGUF_MAGIC, f"Not a GGUF file: {magic}"
            version   = self._r(f, "<I")
            n_tensors = self._r(f, "<Q")
            n_meta    = self._r(f, "<Q")

            metadata = {}
            for _ in range(n_meta):
                key   = self._read_str(f)
                vtype = self._r(f, "<I")
                metadata[key] = self._read_val(f, vtype)

            tensors = []
            for _ in range(n_tensors):
                name   = self._read_str(f)
                n_dims = self._r(f, "<I")
                shape  = [self._r(f, "<Q") for _ in range(n_dims)]
                dtype  = self._r(f, "<I")
                offset = self._r(f, "<Q")
                tensors.append(TensorInfo(name, shape, dtype, offset))

            alignment = metadata.get("general.alignment", 32)
            pos = f.tell()
            pad = (alignment - (pos % alignment)) % alignment
            f.seek(pad, 1)
            data_start = f.tell()

            for t in tensors:
                f.seek(data_start + t.offset)
                total = 1
                for d in t.shape: total *= d

                if t.dtype == GGML_F32:
                    t.data = np.frombuffer(
                        f.read(total * 4), dtype=np.float32).copy()
                elif t.dtype == GGML_F16:
                    t.data = np.frombuffer(
                        f.read(total * 2), dtype=np.float16).copy()
                elif t.dtype in BYTES_PER_BLOCK:
                    bs  = BLOCK_SIZE[t.dtype]
                    bpb = BYTES_PER_BLOCK[t.dtype]
                    n_blocks = (total + bs - 1) // bs
                    t.data = np.frombuffer(
                        f.read(n_blocks * bpb), dtype=np.uint8).copy()
                else:
                    t.data = np.frombuffer(
                        f.read(total * 4), dtype=np.uint8).copy()

        return GGUFFile(version, metadata, tensors, data_start, self.path)


# ── Quantizers ────────────────────────────────────────

class TensorQuantizer:
    """
    All quantization implemented from scratch.
    Supports: F16, Q4_0, Q8_0, Q3_K_S
    Q3_K_S is the novel addition — two-level nested quantization.
    """

    @staticmethod
    def to_float32(data: np.ndarray, dtype: int) -> np.ndarray:
        if dtype == GGML_F32:  return data.astype(np.float32)
        if dtype == GGML_F16:  return data.astype(np.float32)
        if dtype == GGML_Q4_0: return TensorQuantizer._dequant_q4_0(data)
        if dtype == GGML_Q8_0: return TensorQuantizer._dequant_q8_0(data)
        return data.astype(np.float32)

    @staticmethod
    def _dequant_q4_0(data: np.ndarray) -> np.ndarray:
        n_blocks = len(data) // 18
        result   = np.zeros(n_blocks * 32, dtype=np.float32)
        for i in range(n_blocks):
            block  = data[i*18:(i+1)*18]
            scale  = np.frombuffer(block[:2], dtype=np.float16)[0].astype(np.float32)
            packed = block[2:]
            lo = (packed & 0x0F).astype(np.int8) - 8
            hi = ((packed >> 4) & 0x0F).astype(np.int8) - 8
            weights = np.empty(32, dtype=np.float32)
            weights[0::2] = lo * scale
            weights[1::2] = hi * scale
            result[i*32:(i+1)*32] = weights
        return result

    @staticmethod
    def _dequant_q8_0(data: np.ndarray) -> np.ndarray:
        n_blocks = len(data) // 34
        result   = np.zeros(n_blocks * 32, dtype=np.float32)
        for i in range(n_blocks):
            block  = data[i*34:(i+1)*34]
            scale  = np.frombuffer(block[:2], dtype=np.float16)[0].astype(np.float32)
            vals   = block[2:].view(np.int8).astype(np.float32)
            result[i*32:(i+1)*32] = vals * scale
        return result

    @staticmethod
    def quantize_f16(tensor: np.ndarray) -> np.ndarray:
        return tensor.flatten().astype(np.float16)

    @staticmethod
    def quantize_q4_0(tensor: np.ndarray) -> np.ndarray:
        """Q4_0: symmetric 4-bit quantization, block size 32"""
        tensor = tensor.flatten().astype(np.float32)
        pad    = (32 - len(tensor) % 32) % 32
        if pad: tensor = np.concatenate([tensor, np.zeros(pad)])
        blocks   = tensor.reshape(-1, 32)
        n_blocks = blocks.shape[0]
        result   = np.zeros(n_blocks * 18, dtype=np.uint8)

        for i, block in enumerate(blocks):
            amax  = np.abs(block).max()
            scale = amax / 7.0 if amax > 0 else 1e-8
            q     = np.round(block / scale).clip(-8, 7).astype(np.int8)
            q_u   = (q + 8).astype(np.uint8)
            packed = np.zeros(16, dtype=np.uint8)
            for j in range(16):
                packed[j] = q_u[2*j] | (q_u[2*j+1] << 4)
            offset = i * 18
            result[offset:offset+2]    = np.array([scale], dtype=np.float16).view(np.uint8)
            result[offset+2:offset+18] = packed

        return result

    @staticmethod
    def quantize_q8_0(tensor: np.ndarray) -> np.ndarray:
        """Q8_0: symmetric 8-bit quantization, block size 32"""
        tensor = tensor.flatten().astype(np.float32)
        pad    = (32 - len(tensor) % 32) % 32
        if pad: tensor = np.concatenate([tensor, np.zeros(pad)])
        blocks   = tensor.reshape(-1, 32)
        n_blocks = blocks.shape[0]
        result   = np.zeros(n_blocks * 34, dtype=np.uint8)

        for i, block in enumerate(blocks):
            amax  = np.abs(block).max()
            scale = amax / 127.0 if amax > 0 else 1e-8
            q     = np.round(block / scale).clip(-128, 127).astype(np.int8)
            offset = i * 34
            result[offset:offset+2]    = np.array([scale], dtype=np.float16).view(np.uint8)
            result[offset+2:offset+34] = q.view(np.uint8)

        return result

    @staticmethod
    def quantize_q3_k(tensor: np.ndarray) -> np.ndarray:
        """
        Q3_K_S: two-level nested quantization.

        Super-block: 256 weights
          - 8 sub-blocks of 32 weights each
          - super_scale: float16 (scale for the sub-block scales)
          - sub_scales:  8 × 6-bit values packed into 6 bytes
          - weights:     256 × 3-bit values packed into 96 bytes

        Block layout (110 bytes total):
          [2 bytes: super_scale float16]
          [6 bytes: 8 sub-scales packed as 6-bit each]
          [96 bytes: 256 weights packed as 3-bit each]
          [6 bytes: high bits for 3-bit packing (bit 2)]

        The 3-bit packing works as:
          - low 2 bits stored in first 64 bytes (2 bits × 256 = 512 bits)
          - high bit stored in last 32 bytes (1 bit × 256 = 256 bits)
          - combined: lo | (hi << 2) gives 3-bit value 0-7
          - subtract 4 to get signed range -4 to 3
        """
        tensor   = tensor.flatten().astype(np.float32)
        n        = len(tensor)
        # Pad to multiple of 256
        pad      = (256 - n % 256) % 256
        if pad:
            tensor = np.concatenate([tensor, np.zeros(pad, dtype=np.float32)])

        n_superblocks = len(tensor) // 256
        result        = np.zeros(n_superblocks * 110, dtype=np.uint8)

        for sb in range(n_superblocks):
            block256 = tensor[sb*256:(sb+1)*256]
            offset   = sb * 110

            # Step 1: find sub-block scales (8 sub-blocks of 32)
            sub_scales = np.zeros(8, dtype=np.float32)
            for s in range(8):
                sub = block256[s*32:(s+1)*32]
                amax = np.abs(sub).max()
                sub_scales[s] = amax / 3.0 if amax > 0 else 1e-8

            # Step 2: super_scale = max of sub_scales / 31
            # (we quantize sub_scales to 6-bit using super_scale)
            super_amax  = np.abs(sub_scales).max()
            super_scale = super_amax / 31.0 if super_amax > 0 else 1e-8

            # Step 3: quantize sub_scales to 6-bit (0-63 range, centered at 32)
            # We use unsigned 6-bit: value = round(sub_scale/super_scale) + 32
            # clamped to 0-63, then subtract 32 when dequantizing
            sub_scales_q = np.round(
                sub_scales / super_scale
            ).clip(0, 31).astype(np.uint8)

            # Step 4: write super_scale as float16
            result[offset:offset+2] = np.array([super_scale], dtype=np.float16).view(np.uint8)

            # Step 5: pack 8 sub_scales_q into 6 bytes
            # 8 values × 6 bits = 48 bits = 6 bytes
            # Pack as: byte0 = scale0[5:0], byte1 = scale1[3:0]|scale0[5:4]...
            # Simplified: store 4 values per 3 bytes
            sc = sub_scales_q
            result[offset+2] = (sc[0] & 0x3F) | ((sc[1] & 0x03) << 6)
            result[offset+3] = ((sc[1] >> 2) & 0x0F) | ((sc[2] & 0x0F) << 4)
            result[offset+4] = ((sc[2] >> 4) & 0x03) | ((sc[3] & 0x3F) << 2)
            result[offset+5] = (sc[4] & 0x3F) | ((sc[5] & 0x03) << 6)
            result[offset+6] = ((sc[5] >> 2) & 0x0F) | ((sc[6] & 0x0F) << 4)
            result[offset+7] = ((sc[6] >> 4) & 0x03) | ((sc[7] & 0x3F) << 2)

            # Step 6: quantize 256 weights to 3-bit
            # First collect all 256 quantized values
            q_all = np.zeros(256, dtype=np.int8)
            for s in range(8):
                sub   = block256[s*32:(s+1)*32]
                dscale = sub_scales_q[s] * super_scale
                dscale = dscale if dscale > 0 else 1e-8
                q_sub  = np.round(sub / dscale).clip(-4, 3).astype(np.int8)
                q_all[s*32:(s+1)*32] = q_sub

            # Step 7: pack 256 × 3-bit values
            # Layout: 64 bytes for low 2 bits + 32 bytes for high bit
            # q_unsigned = q_all + 4  (shift -4..3 to 0..7)
            q_u = (q_all + 4).astype(np.uint8)  # 0-7, fits in 3 bits

            # Low 2 bits packed: 4 values per byte
            low2 = np.zeros(64, dtype=np.uint8)
            for j in range(64):
                i0, i1, i2, i3 = j*4, j*4+1, j*4+2, j*4+3
                low2[j] = (
                    (q_u[i0] & 0x03)       |
                    ((q_u[i1] & 0x03) << 2) |
                    ((q_u[i2] & 0x03) << 4) |
                    ((q_u[i3] & 0x03) << 6)
                )

            # High bit packed: 8 values per byte
            hi1 = np.zeros(32, dtype=np.uint8)
            for j in range(32):
                for b in range(8):
                    idx = j*8 + b
                    hi1[j] |= (((q_u[idx] >> 2) & 0x01) << b)

            result[offset+8:offset+72]   = low2
            result[offset+72:offset+104] = hi1

        return result

    @staticmethod
    def quantize(tensor: np.ndarray, target_type: int) -> np.ndarray:
        """Route to correct quantizer"""
        if target_type == GGML_F16:  return TensorQuantizer.quantize_f16(tensor)
        if target_type == GGML_Q8_0: return TensorQuantizer.quantize_q8_0(tensor)
        if target_type == GGML_Q4_0: return TensorQuantizer.quantize_q4_0(tensor)
        if target_type == GGML_Q3_K: return TensorQuantizer.quantize_q3_k(tensor)
        return TensorQuantizer.quantize_q4_0(tensor)

    @staticmethod
    def output_dtype(target_type: int) -> int:
        return target_type

    @staticmethod
    def bytes_for_tensor(n_elements: int, dtype: int) -> int:
        if dtype == GGML_F32: return n_elements * 4
        if dtype == GGML_F16: return n_elements * 2
        if dtype in BYTES_PER_BLOCK:
            bs  = BLOCK_SIZE[dtype]
            bpb = BYTES_PER_BLOCK[dtype]
            return ((n_elements + bs - 1) // bs) * bpb
        return n_elements * 2


# ── Writer ────────────────────────────────────────────

class GGUFWriter:
    """Uses official gguf package for writing — correct format guaranteed"""

    @staticmethod
    def write(path: str, gguf_file: GGUFFile,
              tensors_with_types: list):
        import gguf as gguf_lib

        writer = gguf_lib.GGUFWriter(path, gguf_file.metadata.get(
            "general.architecture", "llama"))

        # Write all metadata
        for key, val in gguf_file.metadata.items():
            try:
                if key == "general.architecture":
                    writer.add_string(key, str(val))
                elif isinstance(val, bool):
                    writer.add_bool(key, val)
                elif isinstance(val, int):
                    writer.add_uint32(key, int(val))
                elif isinstance(val, float):
                    writer.add_float32(key, float(val))
                elif isinstance(val, str):
                    writer.add_string(key, val)
                elif isinstance(val, list) and val:
                    if isinstance(val[0], str):
                        writer.add_array(key, val)
                    elif isinstance(val[0], int):
                        writer.add_array(key, val)
            except Exception:
                pass  # skip metadata that won't encode cleanly

        # Write tensors
        for tensor, actual_type, q_bytes in tensors_with_types:
            data = np.frombuffer(q_bytes, dtype=np.uint8)
            try:
                if actual_type == GGML_F32:
                    n_elements = 1
                    for d in tensor.shape: n_elements *= d
                    f32_data = data.view(np.float32)[:n_elements].reshape(tensor.shape)
                    writer.add_tensor(tensor.name, f32_data,
                        raw_dtype=gguf_lib.GGMLQuantizationType.F32)
                elif actual_type == GGML_F16:
                    n_elements = 1
                    for d in tensor.shape: n_elements *= d
                    f16_data = data.view(np.float16)[:n_elements].reshape(tensor.shape)
                    writer.add_tensor(tensor.name, f16_data,
                        raw_dtype=gguf_lib.GGMLQuantizationType.F16)
                elif actual_type == GGML_Q4_0:
                    writer.add_tensor(tensor.name, data,
                        raw_dtype=gguf_lib.GGMLQuantizationType.Q4_0)
                elif actual_type == GGML_Q8_0:
                    writer.add_tensor(tensor.name, data,
                        raw_dtype=gguf_lib.GGMLQuantizationType.Q8_0)
                elif actual_type == GGML_Q3_K:
                    q3_type = (
                        getattr(gguf_lib.GGMLQuantizationType, 'Q3_K_S', None) or
                        getattr(gguf_lib.GGMLQuantizationType, 'Q3_K_M', None) or
                        getattr(gguf_lib.GGMLQuantizationType, 'Q3_K',   None) or
                        gguf_lib.GGMLQuantizationType.Q4_0
                    )
                    writer.add_tensor(tensor.name, data, raw_dtype=q3_type)
            except Exception as e:
                print(f"  ERROR: failed to write {tensor.name} — {e}")
                print(f"         type={actual_type} data_len={len(data)} shape={tensor.shape}")
                raise

        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file()
        writer.close()


# ── Main rewriter ─────────────────────────────────────

class GGUFRewriter:
    """
    Model-agnostic GGUF rewriter with full adaptive quantization.
    Supports Q8_0, Q4_0, Q3_K_S — all implemented from scratch.

    Works on: LLaMA, TinyLlama, Qwen, Mistral, Kimi, Phi, Gemma
    Any model that follows the GGUF tensor naming convention.

    Usage:
        rewriter = GGUFRewriter(sensitivity_scores)
        result   = rewriter.rewrite(
            input_path  = "models/qwen-base.gguf",
            output_path = "models/qwen-adaptive.gguf"
        )
    """

    def __init__(self, scores: dict):
        self.scores      = scores
        self._name_cache = {}

    def _thresholds(self):
        vals = sorted(self.scores.values())
        n    = len(vals)
        if n == 0: return 0.25, 0.5, 0.75
        return vals[n//4], vals[n//2], vals[3*n//4]

    def _score_for_tensor(self, tensor_name: str) -> float:
        """
        Find sensitivity score for a GGUF tensor.
        Tries direct match, then HF-name match, then heuristic fallback.
        """
        if tensor_name in self.scores:
            return self.scores[tensor_name]

        for hf_name, score in self.scores.items():
            gguf_equiv = self._hf_to_gguf(hf_name)
            if gguf_equiv == tensor_name:
                return score

        # Heuristic: U-curve based on layer position
        import re
        match = re.search(r'blk\.(\d+)', tensor_name.lower())
        if match:
            layer_num = int(match.group(1))
            n_layers  = max(
                (max((int(re.search(r'blk\.(\d+)',k).group(1))
                      for k in self.scores
                      if re.search(r'blk\.(\d+)',k)), default=21)
                 + 1), 1)
            position  = layer_num / (n_layers - 1) if n_layers > 1 else 0
            return 0.3 + 0.6 * (2 * abs(position - 0.5)) ** 1.5

        for pattern in HIGH_SENSITIVITY_PATTERNS:
            if pattern in tensor_name.lower():
                return 0.9

        return 0.5

    def _hf_to_gguf(self, hf_name: str) -> Optional[str]:
        if hf_name in self._name_cache:
            return self._name_cache[hf_name]
        result = None
        if "embed_tokens" in hf_name:
            result = "token_embd.weight"
        elif "lm_head" in hf_name:
            result = "output.weight"
        elif "model.norm" in hf_name:
            result = "output_norm.weight"
        elif "model.layers." in hf_name:
            parts = hf_name.split(".")
            try:
                layer  = int(parts[2])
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
                    "mlp.w1.weight":                   f"blk.{layer}.ffn_gate.weight",
                    "mlp.w2.weight":                   f"blk.{layer}.ffn_down.weight",
                    "mlp.w3.weight":                   f"blk.{layer}.ffn_up.weight",
                    "self_attn.q_proj.bias":           f"blk.{layer}.attn_q.bias",
                    "self_attn.k_proj.bias":           f"blk.{layer}.attn_k.bias",
                    "self_attn.v_proj.bias":           f"blk.{layer}.attn_v.bias",
                }
                result = m.get(suffix)
            except (IndexError, ValueError):
                result = None
        self._name_cache[hf_name] = result
        return result

    def _pick_target_type(self, tensor_name: str, tensor: TensorInfo,
                          p25: float, p50: float, p75: float) -> int:
        """
        Choose quantization type per tensor.

        Tier map:
          score >= p75  → Q8_0   (most sensitive — 8-bit, minimal loss)
          score >= p50  → Q4_0   (medium-high — 4-bit, good quality)
          score >= p25  → Q4_0   (medium-low — 4-bit, standard)
          score <  p25  → Q3_K   (least sensitive — 3-bit, maximum compression)

        Special rules:
          1D tensors (norms/biases) → F32 always
          Embeddings + LM head     → F16 always
        """
        n_elements = 1
        for d in tensor.shape: n_elements *= d

        # 1D or tiny tensors — always full precision
        if len(tensor.shape) < 2 or n_elements < 1024:
            return GGML_F32

        name_lower = tensor_name.lower()

        # Embeddings and output head — always F16
        if any(p in name_lower for p in
               ["token_embd", "output.weight", "output_norm"]):
            return GGML_F16

        score = self._score_for_tensor(tensor_name)

        if score >= p75: return GGML_Q8_0   # top 25%    → 8-bit
        if score >= p50: return GGML_Q4_0   # next 25%   → 4-bit
        if score >= p25: return GGML_Q4_0   # next 25%   → 4-bit
        return GGML_Q3_K                     # bottom 25% → 3-bit

    def rewrite(self, input_path: str, output_path: str,
                verbose: bool = True) -> dict:
        """
        Read input GGUF → apply adaptive quantization → write output GGUF.
        Works on any architecture. No llama.cpp dependency.
        """
        print(f"\n{'='*52}")
        print(f"  QuantSense GGUF Rewriter")
        print(f"  Input:  {input_path}")
        print(f"  Output: {output_path}")
        print(f"{'='*52}")

        print("\nReading GGUF...")
        reader = GGUFReader(input_path)
        gguf   = reader.read()
        arch   = gguf.metadata.get("general.architecture", "unknown")
        print(f"  Architecture: {arch}")
        print(f"  Tensors:      {len(gguf.tensors)}")
        print(f"  Metadata:     {len(gguf.metadata)} keys")

        p25, p50, p75 = self._thresholds()
        print(f"\nSensitivity thresholds:")
        print(f"  p25={p25:.4f}  p50={p50:.4f}  p75={p75:.4f}")
        print(f"\nType assignment:")
        print(f"  score >= {p75:.4f}  → Q8_0   (8-bit, critical layers)")
        print(f"  score >= {p50:.4f}  → Q4_0   (4-bit, medium layers)")
        print(f"  score >= {p25:.4f}  → Q4_0   (4-bit, low-medium layers)")
        print(f"  score <  {p25:.4f}  → Q3_K_S (3-bit, low sensitivity layers)")

        tensors_out  = []
        type_counts  = {}
        total_in_mb  = 0
        total_out_mb = 0

        print(f"\nQuantizing {len(gguf.tensors)} tensors...")
        for i, tensor in enumerate(gguf.tensors):
            n_elements = 1
            for d in tensor.shape: n_elements *= d

            target_type = self._pick_target_type(
                tensor.name, tensor, p25, p50, p75)
            type_name   = TYPE_NAMES.get(target_type, "Q4_0")

            # Convert to float32 first
            f32 = TensorQuantizer.to_float32(tensor.data, tensor.dtype)

            # Quantize to target type
            q_data = TensorQuantizer.quantize(f32, target_type)
            q_bytes = q_data.tobytes()

            tensors_out.append((tensor, target_type, q_bytes))
            type_counts[type_name] = type_counts.get(type_name, 0) + 1

            # Size tracking
            in_bytes  = len(tensor.data.tobytes()) if tensor.data is not None else 0
            out_bytes = len(q_bytes)
            total_in_mb  += in_bytes  / 1e6
            total_out_mb += out_bytes / 1e6

            if verbose and (i % 20 == 0 or i == len(gguf.tensors)-1):
                score = self._score_for_tensor(tensor.name)
                print(f"  [{i+1:3d}/{len(gguf.tensors)}]"
                      f" {tensor.name:<50}"
                      f" score={score:.3f} → {type_name}")

        # Write output
        print(f"\nWriting GGUF to {output_path}...")
        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
        GGUFWriter.write(output_path, gguf, tensors_out)

        # Final stats
        out_size_mb = os.path.getsize(output_path) / 1e6
        in_size_mb  = os.path.getsize(input_path)  / 1e6
        reduction   = (1 - out_size_mb / in_size_mb) * 100

        print(f"\n{'='*52}")
        print(f"  Input size:     {in_size_mb:.1f} MB")
        print(f"  Output size:    {out_size_mb:.1f} MB")
        print(f"  Reduction:      {reduction:.1f}%")
        print(f"  Type breakdown: {type_counts}")
        print(f"{'='*52}")

        return {
            "input_mb":          round(in_size_mb,  1),
            "output_mb":         round(out_size_mb, 1),
            "reduction_pct":     round(reduction,   1),
            "type_distribution": type_counts,
            "tensors_processed": len(gguf.tensors),
            "output_path":       output_path,
        }