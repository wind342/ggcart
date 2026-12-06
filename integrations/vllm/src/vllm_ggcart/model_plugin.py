"""vLLM model registration for request-scoped Qwen2 output readouts."""

from __future__ import annotations


def register() -> None:
    """Register the external model class in every vLLM process.

    The class changes no forward computation and loads the same Qwen2 weights.
    It only declares that vLLM may attach a request-scoped adapter to the
    output embedding, an interface already implemented by vLLM for Llama and
    Qwen3.
    """

    from vllm.model_executor.models import ModelRegistry

    ModelRegistry.register_model(
        "Qwen2ForCausalLM",
        "vllm_ggcart.qwen2_output:Qwen2OutputCartridgeForCausalLM",
    )
