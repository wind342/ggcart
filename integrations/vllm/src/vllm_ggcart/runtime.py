"""Request construction for hot-plugging a cartridge into vLLM."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
from transformers import AutoConfig, AutoTokenizer
from vllm import SamplingParams
from vllm.lora.request import LoRARequest

from .adapter import materialize_output_adapter
from .cartridge import CapabilityCartridge


@dataclass(frozen=True)
class PreparedCartridge:
    """A compact cartridge plus its disposable vLLM output adapter."""

    cartridge: CapabilityCartridge
    adapter_dir: Path
    lora_id: int

    @classmethod
    def prepare(
        cls,
        cartridge_path: str | Path,
        adapter_root: str | Path,
        *,
        model: str | Path,
        lora_id: int,
    ) -> "PreparedCartridge":
        cart = CapabilityCartridge.load(cartridge_path)
        config = AutoConfig.from_pretrained(model, local_files_only=Path(model).exists())
        hidden_size = int(config.hidden_size)
        vocab_size = int(config.vocab_size)
        cart.validate(hidden_size=hidden_size, vocab_size=vocab_size)
        adapter_dir = Path(adapter_root) / cart.name
        materialize_output_adapter(
            cart,
            adapter_dir,
            vocab_size=vocab_size,
            base_model_name=str(model),
        )
        return cls(cartridge=cart, adapter_dir=adapter_dir, lora_id=lora_id)

    def lora_request(self) -> LoRARequest:
        return LoRARequest(
            lora_name=self.cartridge.name,
            lora_int_id=self.lora_id,
            lora_path=str(self.adapter_dir.resolve()),
            base_model_name=self.cartridge.base_model,
        )

    def prompt(self, tokenizer: AutoTokenizer, text: str) -> dict:
        """Build a mixed prompt: continuous P followed by untouched tokens."""

        token_ids = tokenizer.encode(text, add_special_tokens=False)
        if not token_ids:
            raise ValueError("Prompt must contain at least one token.")
        placeholder_id = tokenizer.eos_token_id
        if placeholder_id is None:
            placeholder_id = tokenizer.pad_token_id
        if placeholder_id is None:
            placeholder_id = 0

        n_prefix = self.cartridge.n_prefix
        all_ids = [int(placeholder_id)] * n_prefix + [int(x) for x in token_ids]
        is_token = [False] * n_prefix + [True] * len(token_ids)
        embeddings = torch.zeros(
            (len(all_ids), self.cartridge.n_embd), dtype=torch.float32
        )
        embeddings[:n_prefix] = torch.from_numpy(self.cartridge.prefix_embd)
        return {
            "prompt_token_ids": all_ids,
            "prompt_embeds": embeddings,
            "prompt_is_token_ids": is_token,
        }

    def sampling_params(
        self,
        *,
        max_tokens: int = 48,
        temperature: float = 0.0,
        seed: int = 0,
    ) -> SamplingParams:
        logit_bias = {
            int(token_id): float(bias)
            for token_id, bias in zip(
                self.cartridge.active_token_ids,
                self.cartridge.head_b,
                strict=True,
            )
        }
        kwargs = {
            "max_tokens": max_tokens,
            "temperature": temperature,
            "seed": seed,
            "logit_bias": logit_bias,
        }
        if self.cartridge.restrict_to_active:
            kwargs["allowed_token_ids"] = [
                int(x) for x in self.cartridge.active_token_ids
            ]
        return SamplingParams(**kwargs)
