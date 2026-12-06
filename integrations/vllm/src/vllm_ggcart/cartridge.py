"""Reader and validator for the compact ``.ggcart`` binary format."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import struct

import numpy as np


MAGIC = b"GGCART\x01\x00"


@dataclass(frozen=True)
class CapabilityCartridge:
    """A frozen input transform ``P`` and output transform ``H``."""

    name: str
    description: str
    base_model: str
    n_embd: int
    n_embd_out: int
    prefix_embd: np.ndarray
    active_token_ids: np.ndarray
    head_A: np.ndarray
    head_V: np.ndarray
    head_b: np.ndarray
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

    def validate(self, *, hidden_size: int, vocab_size: int) -> None:
        if self.n_embd != hidden_size or self.n_embd_out != hidden_size:
            raise ValueError(
                f"Cartridge widths ({self.n_embd}, {self.n_embd_out}) do not "
                f"match model hidden size {hidden_size}."
            )
        if self.prefix_embd.shape[1] != hidden_size:
            raise ValueError("Invalid prefix width.")
        if self.head_A.shape != (hidden_size, self.rank_h):
            raise ValueError("Invalid head_A shape.")
        if self.head_V.shape != (len(self.active_token_ids), self.rank_h):
            raise ValueError("Invalid head_V shape.")
        if self.head_b.shape != (len(self.active_token_ids),):
            raise ValueError("Invalid head_b shape.")
        if len(np.unique(self.active_token_ids)) != len(self.active_token_ids):
            raise ValueError("Duplicate active token IDs are not allowed.")
        if self.active_token_ids.size and (
            int(self.active_token_ids.min()) < 0
            or int(self.active_token_ids.max()) >= vocab_size
        ):
            raise ValueError("Active token ID is outside the model vocabulary.")

    @classmethod
    def load(cls, path: str | Path) -> "CapabilityCartridge":
        source = Path(path)
        blob = source.read_bytes()
        if len(blob) < 12 or blob[:8] != MAGIC:
            raise ValueError(f"Invalid or truncated .ggcart file: {source}")

        (header_len,) = struct.unpack("<I", blob[8:12])
        if header_len <= 0 or 12 + header_len > len(blob):
            raise ValueError(f"Invalid .ggcart header length: {source}")
        header = json.loads(blob[12 : 12 + header_len].decode("utf-8"))

        n_embd = int(header["n_embd"])
        n_embd_out = int(header["n_embd_out"])
        n_prefix = int(header["n_prefix"])
        n_active = int(header["n_active"])
        rank_h = int(header["rank_h"])
        if min(n_embd, n_embd_out, n_prefix, n_active, rank_h) < 0:
            raise ValueError(f"Negative tensor dimension in {source}")
        if n_embd == 0 or n_embd_out == 0:
            raise ValueError(f"Zero model width in {source}")

        payload_offset = 12 + header_len
        payload = blob[payload_offset:]
        expected_size = (
            n_prefix * n_embd * 2
            + n_active * 4
            + n_embd_out * rank_h * 2
            + n_active * rank_h * 2
            + n_active * 2
        )
        if len(payload) != expected_size:
            raise ValueError(
                f"Invalid payload length in {source}: expected {expected_size}, "
                f"got {len(payload)}"
            )
        expected_hash = header.get("payload_sha256")
        if expected_hash and hashlib.sha256(payload).hexdigest() != expected_hash:
            raise ValueError(f"Payload checksum mismatch in {source}")

        cursor = 0

        def take(nbytes: int) -> bytes:
            nonlocal cursor
            chunk = payload[cursor : cursor + nbytes]
            cursor += nbytes
            return chunk

        prefix = np.frombuffer(
            take(n_prefix * n_embd * 2), dtype=np.float16
        ).astype(np.float32).reshape(n_prefix, n_embd)
        active = np.frombuffer(
            take(n_active * 4), dtype=np.int32
        ).copy()
        head_a = np.frombuffer(
            take(n_embd_out * rank_h * 2), dtype=np.float16
        ).astype(np.float32).reshape(n_embd_out, rank_h)
        head_v = np.frombuffer(
            take(n_active * rank_h * 2), dtype=np.float16
        ).astype(np.float32).reshape(n_active, rank_h)
        head_b = np.frombuffer(
            take(n_active * 2), dtype=np.float16
        ).astype(np.float32).reshape(n_active)

        return cls(
            name=str(header["name"]),
            description=str(header["description"]),
            base_model=str(header["base_model"]),
            n_embd=n_embd,
            n_embd_out=n_embd_out,
            prefix_embd=prefix,
            active_token_ids=active,
            head_A=head_a,
            head_V=head_v,
            head_b=head_b,
            restrict_to_active=bool(header.get("restrict_to_active", False)),
            metadata=dict(header.get("metadata", {})),
        )
