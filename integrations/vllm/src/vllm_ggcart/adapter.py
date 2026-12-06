"""Translate the compact output transform H into vLLM's lm_head carrier."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from safetensors.torch import save_file
import torch

from .cartridge import CapabilityCartridge


def materialize_output_adapter(
    cartridge: CapabilityCartridge,
    output_dir: str | Path,
    *,
    vocab_size: int,
    base_model_name: str,
) -> Path:
    """Materialize ``H`` as an output-only PEFT adapter for vLLM.

    The cartridge remains compact.  vLLM currently expects a dense LoRA-B
    tensor, so this function creates a disposable runtime representation in
    which inactive vocabulary rows are exactly zero.  With ``alpha == rank``
    the vLLM update is exactly ``V @ (A.T @ h)``.
    """

    cartridge.validate(hidden_size=cartridge.n_embd, vocab_size=vocab_size)
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)

    rank = cartridge.rank_h
    lora_a = torch.from_numpy(
        np.ascontiguousarray(cartridge.head_A.T, dtype=np.float16)
    )
    lora_b = torch.zeros((vocab_size, rank), dtype=torch.float16)
    if cartridge.active_token_ids.size:
        indices = torch.from_numpy(cartridge.active_token_ids.astype(np.int64))
        values = torch.from_numpy(
            np.ascontiguousarray(cartridge.head_V, dtype=np.float16)
        )
        lora_b.index_copy_(0, indices, values)

    save_file(
        {
            "base_model.model.lm_head.lora_A.weight": lora_a,
            "base_model.model.lm_head.lora_B.weight": lora_b,
        },
        destination / "adapter_model.safetensors",
        metadata={"format": "pt", "source": "ggcart-output-readout"},
    )
    config = {
        "base_model_name_or_path": base_model_name,
        "bias": "none",
        "fan_in_fan_out": False,
        "inference_mode": True,
        "init_lora_weights": True,
        "lora_alpha": rank,
        "lora_dropout": 0.0,
        "modules_to_save": None,
        "peft_type": "LORA",
        "r": rank,
        "revision": None,
        "target_modules": ["lm_head"],
        "task_type": "CAUSAL_LM",
        "use_rslora": False,
    }
    (destination / "adapter_config.json").write_text(
        json.dumps(config, indent=2) + "\n", encoding="utf-8"
    )
    return destination
