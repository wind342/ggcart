"""Capability cartridges executed by vLLM without changing backbone weights."""

from __future__ import annotations

from typing import Any

__all__ = [
    "CapabilityCartridge",
    "PreparedCartridge",
    "materialize_output_adapter",
]


def __getattr__(name: str) -> Any:
    """Keep ledger verification independent of the optional vLLM runtime."""

    if name == "CapabilityCartridge":
        from .cartridge import CapabilityCartridge

        return CapabilityCartridge
    if name == "PreparedCartridge":
        from .runtime import PreparedCartridge

        return PreparedCartridge
    if name == "materialize_output_adapter":
        from .adapter import materialize_output_adapter

        return materialize_output_adapter
    raise AttributeError(name)
