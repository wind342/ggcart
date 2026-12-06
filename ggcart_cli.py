"""`ggcart` CLI: Hot-swap KB-scale Capability Cartridges on an untouched 4-bit GGUF LLM inside `llama.cpp`.

Usage examples:
  # 1. Inspect a .ggcart skill cartridge
  python ggcart_cli.py inspect cartridges/T1_json_iot.ggcart

  # 2. Run interactive hot-swap showcase across all cartridges + native Q4_K_M
  python ggcart_cli.py demo

  # 3. Run a single prompt with an optional cartridge (omit --cartridge for pure native model)
  python ggcart_cli.py run --cartridge cartridges/T1_json_iot.ggcart --prompt "IoT>> Set chiller in zone B2 to 18 (urgent)\nJSON>>"
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from cartridge import CapabilityCartridge, generate_with_cartridge  # noqa: E402
from llama_cpp_bridge import GGUFModelEngine, LlamaCppRuntime  # noqa: E402

DEFAULT_GGUF = ROOT / "models" / "qwen2.5-1.5b-instruct-q4_k_m.gguf"
DEFAULT_BIN = ROOT / "bin"


def cmd_inspect(args: argparse.Namespace) -> None:
    p = Path(args.cartridge)
    cart = CapabilityCartridge.load(p)
    sz = p.stat().st_size
    print(f"Cartridge      : {cart.name} ({p.name})")
    print(f"File size      : {sz:,} bytes ({sz/1024:.2f} KB)")
    print(f"Description    : {cart.description}")
    print(f"Base model     : {cart.base_model}")
    print(f"Prefix P shape : [{cart.n_prefix}, {cart.n_embd}]")
    print(f"Readout H rank : {cart.rank_h} over {cart.active_token_ids.size} active vocab tokens")
    print(f"Total params   : {cart.num_parameters:,}")


def cmd_run(args: argparse.Namespace) -> None:
    rt = LlamaCppRuntime(DEFAULT_BIN, quiet=True)
    eng = GGUFModelEngine(rt, args.model, n_gpu_layers=-1)
    cart = CapabilityCartridge.load(args.cartridge) if args.cartridge else None
    prompt = args.prompt.replace("\\n", "\n")
    t0 = time.perf_counter()
    text, ids, _ = generate_with_cartridge(eng, prompt, cartridge=cart, max_new_tokens=args.max_tokens)
    dt = time.perf_counter() - t0
    mode = f"Cartridge [{cart.name}] ({Path(args.cartridge).stat().st_size/1024:.1f} KB)" if cart else "Native Untouched Q4_K_M"
    print(f"[{mode}] ({len(ids)} tokens in {dt*1000:.1f} ms)")
    print(text)
    eng.close()


def cmd_demo(args: argparse.Namespace) -> None:
    rt = LlamaCppRuntime(DEFAULT_BIN, quiet=True)
    eng = GGUFModelEngine(rt, args.model, n_gpu_layers=-1)

    c1 = CapabilityCartridge.load(ROOT / "cartridges" / "T1_json_iot.ggcart")
    c2 = CapabilityCartridge.load(ROOT / "cartridges" / "T2_incident_route.ggcart")
    c3 = CapabilityCartridge.load(ROOT / "cartridges" / "T3_symbolic_ops.ggcart")

    demos = [
        ("Slot 1: IoT JSON Compiler", c1, "IoT>> Please switch C3 cooling unit to level 14 [critical priority]\nJSON>>", 28),
        ("Slot 2: Incident Router", c2, "ALERT>> Primary Postgres replica WAL lag exceeded 940s on vault-svc shard\nROUTE>>", 10),
        ("Slot 3: Unseen @/#/$ Ops", c3, "CALC>> 13 @ 6 =", 8),
    ]

    print("=" * 76)
    print(" GGUF Capability Cartridges Live Hot-Swap Demo (llama.cpp b13030 + Q4_K_M)")
    print("=" * 76)
    for title, cart, prompt, mtok in demos:
        raw_out, _, _ = generate_with_cartridge(eng, prompt, cartridge=None, max_new_tokens=mtok)
        plug_out, _, _ = generate_with_cartridge(eng, prompt, cartridge=cart, max_new_tokens=mtok)
        print(f"\n--- {title} ({cart.num_parameters:,} params) ---")
        print(f"Prompt            : {prompt!r}")
        print(f"Zero-shot Q4_K_M  : {raw_out!r}")
        print(f"Plugged .ggcart   : {plug_out!r}")

    chat_p = "<|im_start|>user\n用一句话解释什么是量子隧穿效应。<|im_end|>\n<|im_start|>assistant\n"
    native_out, _, _ = generate_with_cartridge(eng, chat_p, cartridge=None, max_new_tokens=48)
    print("\n--- Unplugged Native Chat (100% Exact Original Q4_K_M) ---")
    print(native_out)
    eng.close()


def main() -> None:
    ap = argparse.ArgumentParser(description="GGUF Capability Cartridge CLI for llama.cpp")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_ins = sub.add_parser("inspect", help="Inspect a .ggcart skill cartridge")
    p_ins.add_argument("cartridge")
    p_ins.set_defaults(func=cmd_inspect)

    p_run = sub.add_parser("run", help="Run generation on Q4_K_M GGUF with optional cartridge")
    p_run.add_argument("--model", default=str(DEFAULT_GGUF))
    p_run.add_argument("--cartridge", default=None)
    p_run.add_argument("--prompt", required=True)
    p_run.add_argument("--max-tokens", type=int, default=32)
    p_run.set_defaults(func=cmd_run)

    p_demo = sub.add_parser("demo", help="Run interactive multi-cartridge hot-swap showcase")
    p_demo.add_argument("--model", default=str(DEFAULT_GGUF))
    p_demo.set_defaults(func=cmd_demo)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
