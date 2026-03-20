# engine/loader.py
# GGUF is the file format Ollama uses to store models.
# This file reads it into Python without using HuggingFace or any magic library.
# We're essentially writing a binary file parser.

import struct
import numpy as np
from pathlib import Path

# GGUF data type codes → numpy types
# These are defined in the GGUF spec — each number means a specific precision
GGUF_TYPES = {
    0: np.uint8,   4: np.float16,  # most weights are float16
    1: np.int8,    5: np.float32,
    2: np.uint16,  6: np.float64,
    3: np.int16,   7: np.int32,
    8: np.uint32,  9: np.int64,
    10: np.uint64,
}

# Quantized types — these are compressed formats we'll decompress
QUANT_TYPES = {2: "Q4_0", 3: "Q4_1", 7: "Q8_0", 8: "Q8_1"}

class GGUFLoader:
    """
    Reads a GGUF file and gives us:
    - metadata (model name, architecture, layer count, etc.)
    - tensors (the actual weight matrices for each layer)
    
    Think of it as: unzip + parse for AI model files.
    """

    def __init__(self, path: str):
        self.path = Path(path)
        self.metadata = {}
        self.tensors = {}
        self._load()

    def _read(self, f, fmt):
        """Read bytes from file and unpack into Python value"""
        size = struct.calcsize(fmt)
        return struct.unpack(fmt, f.read(size))[0]

    def _read_string(self, f):
        """GGUF strings are: [length as uint64][bytes]"""
        length = self._read(f, "<Q")  # Q = uint64, < = little-endian
        return f.read(length).decode("utf-8", errors="replace")

    def _read_value(self, f, vtype):
        """Read a metadata value based on its type code"""
        type_map = {
            0: ("<B", 1), 1: ("<b", 1), 2: ("<H", 2), 3: ("<h", 2),
            4: ("<I", 4), 5: ("<i", 4), 6: ("<f", 4), 7: ("<d", 8),
            8: ("<Q", 8), 9: ("<q", 8), 10: ("<B", 1),
        }
        if vtype == 8:   # bool
            return bool(self._read(f, "<B"))
        if vtype == 11:  # string
            return self._read_string(f)
        if vtype == 12:  # array
            arr_type = self._read(f, "<I")
            arr_len  = self._read(f, "<Q")
            return [self._read_value(f, arr_type) for _ in range(arr_len)]
        if vtype in type_map:
            fmt, _ = type_map[vtype]
            return self._read(f, fmt)
        return None

    def _load(self):
        """Parse the full GGUF file"""
        with open(self.path, "rb") as f:
            # -- Header --
            magic   = f.read(4)
            assert magic == b"GGUF", f"Not a GGUF file: {magic}"
            version = self._read(f, "<I")
            n_tensors = self._read(f, "<Q")
            n_meta    = self._read(f, "<Q")

            # -- Metadata key-value pairs --
            for _ in range(n_meta):
                key   = self._read_string(f)
                vtype = self._read(f, "<I")
                self.metadata[key] = self._read_value(f, vtype)

            # -- Tensor info (name, shape, type, offset) --
            tensor_infos = []
            for _ in range(n_tensors):
                name   = self._read_string(f)
                n_dims = self._read(f, "<I")
                dims   = [self._read(f, "<Q") for _ in range(n_dims)]
                dtype  = self._read(f, "<I")
                offset = self._read(f, "<Q")
                tensor_infos.append((name, dims, dtype, offset))

            # -- Align to next 32-byte boundary (GGUF spec requirement) --
            alignment = self.metadata.get("general.alignment", 32)
            pos = f.tell()
            pad = (alignment - (pos % alignment)) % alignment
            f.seek(pad, 1)
            data_start = f.tell()

            # -- Read actual tensor data --
            for name, dims, dtype, offset in tensor_infos:
                f.seek(data_start + offset)
                total = 1
                for d in dims: total *= d

                if dtype in GGUF_TYPES:
                    arr = np.frombuffer(f.read(total * np.dtype(GGUF_TYPES[dtype]).itemsize), dtype=GGUF_TYPES[dtype])
                else:
                    # Quantized — read raw bytes, store as uint8
                    # We'll dequantize in quantizer.py
                    block_size = 32 if dtype in (2, 3) else 32
                    n_blocks   = (total + block_size - 1) // block_size
                    bytes_per  = 18 if dtype == 2 else 20  # Q4_0=18, Q4_1=20
                    arr = np.frombuffer(f.read(n_blocks * bytes_per), dtype=np.uint8)

                self.tensors[name] = {"data": arr, "shape": dims, "dtype": dtype}

        print(f"✓ Loaded {self.path.name}")
        print(f"  Tensors: {len(self.tensors)}")
        print(f"  Arch:    {self.metadata.get('general.architecture', 'unknown')}")
        print(f"  Layers:  {self.metadata.get('llama.block_count', 'unknown')}")

    def get_tensor(self, name):
        return self.tensors.get(name)

    def list_tensors(self):
        for name, info in self.tensors.items():
            print(f"  {name:<60} shape={info['shape']}  dtype={info['dtype']}")


if __name__ == "__main__":
    import sys
    path = sys.argv[1] if len(sys.argv) > 1 else "models/tinyllama.gguf"
    loader = GGUFLoader(path)
    loader.list_tensors()