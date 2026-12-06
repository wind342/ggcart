"""Compact binary `.ggcart` (GGUF Capability Cartridge) format and runtime applier.

Implements Paper 5's Append-Only Capability Path:
    Y_k(x) = H_{psi_k}( F_theta( P_{phi_k}(x) ) ),   Delta theta = 0

around an untouched quantized GGUF model running inside `llama.cpp`:
- `P_{phi_k}`: `float16[n_prefix, n_embd]` continuous prefix vectors injected via
  `llama_batch_ext_add_embd` prior to discrete prompt tokens.
- `H_{psi_k}`: Low-rank hidden-state residual readout acting on `h = llama_get_embeddings_ith(ctx, -1)`
  and native logits `z_0 = llama_get_logits_ith(ctx, -1)`:
      z_k[S] = z_0[S] + V_S @ (A^T @ h) + b_S
  where `S` (`uint32[n_active_vocab]`) is the active target sub-vocabulary (or full class token set),
  `A` is `float16[n_embd_out, rank_h]`, `V_S` is `float16[n_active_vocab, rank_h]`, and `b_S` is `float16[n_active_vocab]`.

Typical file size on a 1.5B LLM (`n_embd = 1536`, `n_prefix = 4`, `rank_h = 4`, `|S| = 256`):
  - P:   4 * 1536 * 2B = 12,288 B
  - A:   1536 * 4 * 2B = 12,288 B
  - V_S: 256 * 4 * 2B  =  2,048 B
  - b_S: 256 * 2B      =    512 B
  - S:   256 * 4B      =  1,024 B
  Total ~ 28 KB per standalone capability cartridge!
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import struct
import numpy as np

MAGIC = b"GGCART\x01\x00"


@dataclass
class CapabilityCartridge:
    name: str
    description: str
    base_model: str
    n_embd: int
    n_embd_out: int
    prefix_embd: np.ndarray        # float32 [n_prefix, n_embd]
    active_token_ids: np.ndarray   # int32   [n_active]
    head_A: np.ndarray             # float32 [n_embd_out, rank_h]
    head_V: np.ndarray             # float32 [n_active, rank_h]
    head_b: np.ndarray             # float32 [n_active]
    restrict_to_active: bool = False
    metadata: dict | None = None

    @property
    def n_prefix(self) -> int:
        return int(self.prefix_embd.shape[0])

    @property
    def rank_h(self) -> int:
        return int(self.head_A.shape[1])

    @property
    def num_parameters(self) -> int:
        return int(
            self.prefix_embd.size
            + self.head_A.size
            + self.head_V.size
            + self.head_b.size
        )

    def apply_readout(self, h: np.ndarray, z_native: np.ndarray) -> np.ndarray:
        """Compute z_k from final hidden state h and native logits z_0 without mutating z_native."""
        z_out = z_native.copy()
        if self.active_token_ids.size > 0:
            if self.rank_h > 0:
                proj = self.head_A.T @ h  # [rank_h]
                delta = (self.head_V @ proj) + self.head_b
            else:
                delta = self.head_b
            if self.restrict_to_active:
                masked = np.full_like(z_out, -1e9)
                masked[self.active_token_ids] = z_out[self.active_token_ids] + delta
                return masked
            z_out[self.active_token_ids] += delta
        return z_out

    def validate_for_engine(self, engine) -> None:
        """Reject cartridges that cannot be applied to the loaded model."""
        if self.n_embd != int(engine.n_embd):
            raise ValueError(f"Prefix width {self.n_embd} does not match model width {engine.n_embd}")
        if self.n_embd_out != int(engine.n_embd_out):
            raise ValueError(
                f"Readout width {self.n_embd_out} does not match model output width {engine.n_embd_out}"
            )
        if self.active_token_ids.size and (
            int(self.active_token_ids.min()) < 0
            or int(self.active_token_ids.max()) >= int(engine.n_vocab)
        ):
            raise ValueError("Cartridge active-token IDs fall outside the loaded model vocabulary")

    def save(self, path: str | Path) -> int:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)

        p_f16 = np.ascontiguousarray(self.prefix_embd, dtype=np.float16)
        s_i32 = np.ascontiguousarray(self.active_token_ids, dtype=np.int32)
        a_f16 = np.ascontiguousarray(self.head_A, dtype=np.float16)
        v_f16 = np.ascontiguousarray(self.head_V, dtype=np.float16)
        b_f16 = np.ascontiguousarray(self.head_b, dtype=np.float16)

        payload = (
            p_f16.tobytes()
            + s_i32.tobytes()
            + a_f16.tobytes()
            + v_f16.tobytes()
            + b_f16.tobytes()
        )
        header = {
            "name": self.name,
            "description": self.description,
            "base_model": self.base_model,
            "n_embd": int(self.n_embd),
            "n_embd_out": int(self.n_embd_out),
            "n_prefix": int(p_f16.shape[0]),
            "n_active": int(s_i32.shape[0]),
            "rank_h": int(a_f16.shape[1]),
            "restrict_to_active": bool(self.restrict_to_active),
            "num_parameters": self.num_parameters,
            "metadata": self.metadata or {},
            "payload_sha256": hashlib.sha256(payload).hexdigest(),
        }
        header_bytes = json.dumps(header, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        blob = MAGIC + struct.pack("<I", len(header_bytes)) + header_bytes + payload
        out_path.write_bytes(blob)
        return len(blob)

    @classmethod
    def load(cls, path: str | Path) -> "CapabilityCartridge":
        blob = Path(path).read_bytes()
        if len(blob) < 12:
            raise ValueError(f"Truncated .ggcart file: {path}")
        if blob[:8] != MAGIC:
            raise ValueError(f"Invalid .ggcart magic in {path}")
        (hlen,) = struct.unpack("<I", blob[8:12])
        if hlen <= 0 or 12 + hlen > len(blob):
            raise ValueError(f"Invalid .ggcart header length in {path}")
        header = json.loads(blob[12 : 12 + hlen].decode("utf-8"))
        offset = 12 + hlen

        n_embd = int(header["n_embd"])
        n_embd_out = int(header["n_embd_out"])
        n_prefix = int(header["n_prefix"])
        n_active = int(header["n_active"])
        rank_h = int(header["rank_h"])
        if min(n_embd, n_embd_out, n_prefix, n_active, rank_h) < 0 or n_embd == 0 or n_embd_out == 0:
            raise ValueError(f"Invalid .ggcart tensor dimensions in {path}")
        expected_payload = (
            n_prefix * n_embd * 2
            + n_active * 4
            + n_embd_out * rank_h * 2
            + n_active * rank_h * 2
            + n_active * 2
        )
        payload = blob[offset:]
        if len(payload) != expected_payload:
            raise ValueError(
                f"Invalid .ggcart payload length in {path}: expected {expected_payload}, got {len(payload)}"
            )
        expected_hash = header.get("payload_sha256")
        if expected_hash and hashlib.sha256(payload).hexdigest() != expected_hash:
            raise ValueError(f".ggcart payload checksum mismatch in {path}")

        def take(nbytes: int) -> bytes:
            nonlocal offset
            chunk = blob[offset : offset + nbytes]
            offset += nbytes
            return chunk

        p_f32 = np.frombuffer(take(n_prefix * n_embd * 2), dtype=np.float16).astype(np.float32).reshape(n_prefix, n_embd)
        s_i32 = np.frombuffer(take(n_active * 4), dtype=np.int32).copy()
        a_f32 = np.frombuffer(take(n_embd_out * rank_h * 2), dtype=np.float16).astype(np.float32).reshape(n_embd_out, rank_h)
        v_f32 = np.frombuffer(take(n_active * rank_h * 2), dtype=np.float16).astype(np.float32).reshape(n_active, rank_h)
        b_f32 = np.frombuffer(take(n_active * 2), dtype=np.float16).astype(np.float32).reshape(n_active)

        return cls(
            name=header["name"],
            description=header["description"],
            base_model=header["base_model"],
            n_embd=n_embd,
            n_embd_out=n_embd_out,
            prefix_embd=p_f32,
            active_token_ids=s_i32,
            head_A=a_f32,
            head_V=v_f32,
            head_b=b_f32,
            restrict_to_active=header.get("restrict_to_active", False),
            metadata=header.get("metadata", {}),
        )


def generate_with_cartridge(
    engine,
    prompt_text: str,
    cartridge: CapabilityCartridge | None = None,
    max_new_tokens: int = 48,
) -> tuple[str, list[int], np.ndarray]:
    """Greedy deterministic generation on untouched GGUF model, with optional hot-plugged cartridge.

    Returns (decoded_text, generated_token_ids, first_step_logits).
    """
    prompt_ids = engine.tokenize(prompt_text, add_special=False, parse_special=True)
    if cartridge is not None:
        cartridge.validate_for_engine(engine)
    prefix = cartridge.prefix_embd if cartridge is not None else None

    h, z0, pos = engine.forward_prefill(prompt_ids, prefix_embd=prefix)
    z = cartridge.apply_readout(h, z0) if cartridge is not None else z0
    first_logits = z.copy()

    gen_ids: list[int] = []
    next_tok = int(np.argmax(z))
    for _ in range(max_new_tokens):
        if next_tok in engine.stop_ids:
            break
        gen_ids.append(next_tok)
        if len(gen_ids) >= max_new_tokens:
            break
        h, z0 = engine.forward_step(next_tok, pos)
        pos += 1
        z = cartridge.apply_readout(h, z0) if cartridge is not None else z0
        next_tok = int(np.argmax(z))

    return engine.detokenize(gen_ids), gen_ids, first_logits


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()
