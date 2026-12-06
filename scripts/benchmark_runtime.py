"""Matched runtime benchmark for native GGUF, ggcart, and GGUF LoRA.

Every mode receives the same prompt and the same fixed decode-token stream. The
reported decode rate is the median across repeated runs and includes ggcart's
external readout computation. This isolates runtime overhead from output length
and early-stop differences.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import platform
import statistics
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cartridge import CapabilityCartridge  # noqa: E402
from llama_cpp_bridge import GGUFModelEngine, LlamaCppRuntime  # noqa: E402
from tasks import build_native_probes  # noqa: E402


def _fixed_tokens(engine: GGUFModelEngine, count: int) -> list[int]:
    source = engine.tokenize(
        "This fixed continuation is used only to compare identical decode workloads. " * 16,
        add_special=False,
        parse_special=True,
    )
    if not source:
        raise RuntimeError("Tokenizer returned no fixed benchmark tokens")
    return (source * ((count + len(source) - 1) // len(source)))[:count]


def _one_run(
    engine: GGUFModelEngine,
    prompt_ids: list[int],
    decode_ids: list[int],
    cartridge: CapabilityCartridge | None,
) -> tuple[float, float]:
    prefix = cartridge.prefix_embd if cartridge is not None else None
    t0 = time.perf_counter()
    _h, _z, pos = engine.forward_prefill(prompt_ids, prefix_embd=prefix)
    prefill_ms = (time.perf_counter() - t0) * 1000.0
    t0 = time.perf_counter()
    for token_id in decode_ids:
        h, z0 = engine.forward_step(token_id, pos)
        pos += 1
        if cartridge is not None:
            cartridge.apply_readout(h, z0)
    elapsed = time.perf_counter() - t0
    return len(decode_ids) / elapsed, prefill_ms


def _measure(
    engine: GGUFModelEngine,
    prompt_ids: list[int],
    decode_ids: list[int],
    cartridge: CapabilityCartridge | None,
    warmup: int,
    repeats: int,
) -> dict:
    if cartridge is not None:
        cartridge.validate_for_engine(engine)
    for _ in range(warmup):
        _one_run(engine, prompt_ids, decode_ids, cartridge)
    rates, prefills = [], []
    for _ in range(repeats):
        rate, prefill = _one_run(engine, prompt_ids, decode_ids, cartridge)
        rates.append(rate)
        prefills.append(prefill)
    return {
        "decode_tok_per_sec_median": round(statistics.median(rates), 3),
        "decode_tok_per_sec_min": round(min(rates), 3),
        "decode_tok_per_sec_max": round(max(rates), 3),
        "prefill_ms_median": round(statistics.median(prefills), 3),
        "decode_tok_per_sec_runs": [round(x, 3) for x in rates],
        "prefill_ms_runs": [round(x, 3) for x in prefills],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, default=ROOT / "models" / "qwen2.5-1.5b-instruct-q4_k_m.gguf")
    parser.add_argument("--bin-dir", type=Path, default=ROOT / "bin")
    parser.add_argument("--cartridge", type=Path, default=ROOT / "cartridges" / "T1_json_iot.ggcart")
    parser.add_argument("--lora", type=Path, default=ROOT / "results" / "lora_after_T3_final.gguf")
    parser.add_argument("--decode-tokens", type=int, default=64)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=9)
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "runtime_benchmark_matched.json")
    args = parser.parse_args()

    runtime = LlamaCppRuntime(args.bin_dir, quiet=True)
    engine = GGUFModelEngine(runtime, args.model, n_gpu_layers=-1)
    cartridge = CapabilityCartridge.load(args.cartridge)
    prompt = build_native_probes()[4]
    prompt_ids = engine.tokenize(prompt, add_special=False, parse_special=True)
    decode_ids = _fixed_tokens(engine, args.decode_tokens)

    engine.set_lora(None)
    native = _measure(engine, prompt_ids, decode_ids, None, args.warmup, args.repeats)
    ggcart = _measure(engine, prompt_ids, decode_ids, cartridge, args.warmup, args.repeats)

    lora_ptr = engine.load_lora(args.lora)
    try:
        engine.set_lora(lora_ptr, scale=1.0)
        lora = _measure(engine, prompt_ids, decode_ids, None, args.warmup, args.repeats)
    finally:
        engine.set_lora(None)
        engine.free_lora(lora_ptr)
        engine.close()

    result = {
        "protocol": "matched prompt and fixed decode-token stream; median over repeated runs",
        "llama_cpp_build": "b13030",
        "platform": platform.platform(),
        "numpy": np.__version__,
        "model": args.model.name,
        "prompt": prompt,
        "prompt_tokens": len(prompt_ids),
        "decode_tokens_per_run": len(decode_ids),
        "warmup_runs": args.warmup,
        "measured_runs": args.repeats,
        "native_q4_k_m": native,
        "ggcart_t1": ggcart,
        "sequential_lora_final": lora,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
