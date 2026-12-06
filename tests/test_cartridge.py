from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cartridge import CapabilityCartridge  # noqa: E402


class _Engine:
    n_embd = 3
    n_embd_out = 3
    n_vocab = 8


class CartridgeTests(unittest.TestCase):
    def make_cartridge(self) -> CapabilityCartridge:
        return CapabilityCartridge(
            name="test",
            description="round trip",
            base_model="fixture",
            n_embd=3,
            n_embd_out=3,
            prefix_embd=np.arange(6, dtype=np.float32).reshape(2, 3),
            active_token_ids=np.array([1, 4], dtype=np.int32),
            head_A=np.arange(6, dtype=np.float32).reshape(3, 2) / 10,
            head_V=np.arange(4, dtype=np.float32).reshape(2, 2) / 10,
            head_b=np.array([0.1, -0.2], dtype=np.float32),
            metadata={"fixture": True},
        )

    def test_round_trip_and_checksum(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "test.ggcart"
            original = self.make_cartridge()
            original.save(path)
            loaded = CapabilityCartridge.load(path)
            loaded.validate_for_engine(_Engine())
            np.testing.assert_array_equal(loaded.active_token_ids, original.active_token_ids)
            np.testing.assert_allclose(loaded.prefix_embd, original.prefix_embd, atol=1e-3)
            self.assertEqual(loaded.metadata, {"fixture": True})

    def test_corruption_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "test.ggcart"
            self.make_cartridge().save(path)
            blob = bytearray(path.read_bytes())
            blob[-1] ^= 1
            path.write_bytes(blob)
            with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                CapabilityCartridge.load(path)

    def test_truncation_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "test.ggcart"
            self.make_cartridge().save(path)
            path.write_bytes(path.read_bytes()[:-3])
            with self.assertRaisesRegex(ValueError, "payload length"):
                CapabilityCartridge.load(path)

    def test_model_mismatch_is_rejected(self) -> None:
        cart = self.make_cartridge()
        bad_engine = _Engine()
        bad_engine.n_embd = 4
        with self.assertRaisesRegex(ValueError, "does not match"):
            cart.validate_for_engine(bad_engine)


if __name__ == "__main__":
    unittest.main()
