"""Pure-Python GGUF v3 LoRA Adapter Exporter for `llama.cpp` (`llama_adapter_lora_init`).

Writes standard GGUF v3 LoRA files (`general.type = "adapter"`, `adapter.type = "lora"`)
with 32-byte tensor alignment so sequential shared internal LoRA trained in PyTorch can be
evaluated directly inside `llama.cpp` (`llama.dll`) on the exact same 4-bit `Q4_K_M.gguf` model!
"""

from __future__ import annotations

from pathlib import Path
import struct
import numpy as np

GGUF_MAGIC = b"GGUF"
GGUF_VERSION = 3
GGUF_DEFAULT_ALIGNMENT = 32

# GGUF metadata value types
GGUF_TYPE_UINT32 = 4
GGUF_TYPE_INT32 = 5
GGUF_TYPE_FLOAT32 = 6
GGUF_TYPE_STRING = 8

# GGML tensor types
GGML_TYPE_F32 = 0


def _pack_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _align_up(n: int, align: int = GGUF_DEFAULT_ALIGNMENT) -> int:
    return (n + align - 1) // align * align


def export_qwen2_lora_to_gguf(
    out_path: str | Path,
    lora_tensors: dict[str, np.ndarray],
    lora_alpha: float,
    arch: str = "qwen2",
) -> int:
    """Export `{gguf_tensor_name: float32_2d_array}` into a valid `llama.cpp` GGUF v3 LoRA file.

    Note on ggml dimension convention:
      For a NumPy C-contiguous 2D array `arr` of shape `(rows, cols)`:
      - `ne[0] = cols` (contiguous inner dimension)
      - `ne[1] = rows` (outer dimension)
      In `llama.cpp` (`build_lora_mm`):
      - `lora_a` expects `ne = [in_features, rank]`  -> NumPy shape `(rank, in_features)`
      - `lora_b` expects `ne = [rank, out_features]` -> NumPy shape `(out_features, rank)`
      which matches PyTorch `nn.Linear` LoRA shapes `lora_A: (r, in)` and `lora_B: (out, r)` directly!
    """
    kvs = [
        ("general.type", GGUF_TYPE_STRING, _pack_str("adapter")),
        ("general.architecture", GGUF_TYPE_STRING, _pack_str(arch)),
        ("adapter.type", GGUF_TYPE_STRING, _pack_str("lora")),
        ("adapter.lora.alpha", GGUF_TYPE_FLOAT32, struct.pack("<f", float(lora_alpha))),
    ]

    prepared: list[tuple[str, tuple[int, int], bytes]] = []
    for name in sorted(lora_tensors.keys()):
        arr = np.ascontiguousarray(lora_tensors[name], dtype=np.float32)
        if arr.ndim != 2:
            raise ValueError(f"Expected 2D LoRA tensor for {name}, got shape {arr.shape}")
        rows, cols = arr.shape
        ne = (cols, rows)  # ggml inner-first dimensions
        prepared.append((name, ne, arr.tobytes()))

    buf = bytearray()
    buf += GGUF_MAGIC
    buf += struct.pack("<I", GGUF_VERSION)
    buf += struct.pack("<Q", len(prepared))
    buf += struct.pack("<Q", len(kvs))

    for k, vtype, vbytes in kvs:
        buf += _pack_str(k)
        buf += struct.pack("<I", vtype)
        buf += vbytes

    # Tensor info table
    data_offset = 0
    tensor_offsets: list[int] = []
    for name, ne, raw in prepared:
        data_offset = _align_up(data_offset)
        tensor_offsets.append(data_offset)
        buf += _pack_str(name)
        buf += struct.pack("<I", 2)  # n_dims = 2
        buf += struct.pack("<QQ", ne[0], ne[1])
        buf += struct.pack("<I", GGML_TYPE_F32)
        buf += struct.pack("<Q", data_offset)
        data_offset += len(raw)

    # Pad header up to alignment
    pad_hdr = _align_up(len(buf)) - len(buf)
    buf += b"\x00" * pad_hdr
    base_data_pos = len(buf)

    for (_name, _ne, raw), rel_off in zip(prepared, tensor_offsets):
        cur_rel = len(buf) - base_data_pos
        if cur_rel < rel_off:
            buf += b"\x00" * (rel_off - cur_rel)
        buf += raw

    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(bytes(buf))
    return len(buf)
