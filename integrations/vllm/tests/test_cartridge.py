from __future__ import annotations

from pathlib import Path

import numpy as np
from safetensors.torch import load_file

from vllm_ggcart.adapter import materialize_output_adapter
from vllm_ggcart.cartridge import CapabilityCartridge


REPOSITORY_ROOT = Path(__file__).resolve().parents[3]


def test_published_cartridges_load_and_validate() -> None:
    paths = sorted((REPOSITORY_ROOT / "cartridges").glob("*.ggcart"))
    assert len(paths) == 3
    for path in paths:
        cart = CapabilityCartridge.load(path)
        cart.validate(hidden_size=1536, vocab_size=151936)
        assert cart.num_parameters > 0


def test_materialized_lm_head_matches_compact_readout(tmp_path: Path) -> None:
    cart = CapabilityCartridge.load(
        REPOSITORY_ROOT / "cartridges" / "T1_json_iot.ggcart"
    )
    adapter_dir = materialize_output_adapter(
        cart,
        tmp_path / "adapter",
        vocab_size=151936,
        base_model_name="Qwen/Qwen2.5-1.5B-Instruct",
    )
    tensors = load_file(adapter_dir / "adapter_model.safetensors")
    a = tensors["base_model.model.lm_head.lora_A.weight"].float().numpy()
    b = tensors["base_model.model.lm_head.lora_B.weight"].float().numpy()
    rng = np.random.default_rng(7)
    hidden = rng.standard_normal(cart.n_embd).astype(np.float32)

    dense_delta = b @ (a @ hidden)
    compact_delta = cart.head_V @ (cart.head_A.T @ hidden)
    np.testing.assert_allclose(
        dense_delta[cart.active_token_ids], compact_delta, rtol=3e-3, atol=3e-3
    )
    inactive = np.ones(len(dense_delta), dtype=bool)
    inactive[cart.active_token_ids] = False
    assert np.count_nonzero(dense_delta[inactive]) == 0
