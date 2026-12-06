"""Qwen2 declaration that exposes vLLM's existing output-adapter path."""

from __future__ import annotations

from vllm.model_executor.models.qwen2 import Qwen2ForCausalLM


class Qwen2OutputCartridgeForCausalLM(Qwen2ForCausalLM):
    """Unmodified Qwen2 computation with output-embedding adapter support."""

    embedding_modules = {
        "embed_tokens": "input_embeddings",
        "lm_head": "output_embeddings",
    }
