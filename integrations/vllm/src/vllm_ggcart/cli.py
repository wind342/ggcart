"""Small command line interface for conversion and a live vLLM run."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from transformers import AutoTokenizer
from vllm import LLM

from .cartridge import CapabilityCartridge
from .runtime import PreparedCartridge


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="vllm-ggcart")
    sub = parser.add_subparsers(dest="command", required=True)

    inspect_cmd = sub.add_parser("inspect", help="Inspect a compact cartridge")
    inspect_cmd.add_argument("cartridge")

    run_cmd = sub.add_parser("run", help="Run one request through vLLM")
    run_cmd.add_argument("--model", required=True)
    run_cmd.add_argument("--cartridge", required=True)
    run_cmd.add_argument("--prompt", required=True)
    run_cmd.add_argument("--adapter-root", default="runtime_adapters")
    run_cmd.add_argument("--max-tokens", type=int, default=48)
    run_cmd.add_argument("--gpu-memory-utilization", type=float, default=0.75)
    run_cmd.add_argument("--max-model-len", type=int, default=2048)
    return parser


def _inspect(path: str) -> None:
    cart = CapabilityCartridge.load(path)
    print(
        json.dumps(
            {
                "name": cart.name,
                "description": cart.description,
                "base_model": cart.base_model,
                "prefix_shape": list(cart.prefix_embd.shape),
                "active_tokens": len(cart.active_token_ids),
                "readout_rank": cart.rank_h,
                "parameters": cart.num_parameters,
                "restrict_to_active": cart.restrict_to_active,
            },
            indent=2,
        )
    )


def _run(args: argparse.Namespace) -> None:
    model_path = Path(args.model).resolve()
    prepared = PreparedCartridge.prepare(
        args.cartridge,
        args.adapter_root,
        model=model_path,
        lora_id=1,
    )
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    engine = LLM(
        model=str(model_path),
        enable_lora=True,
        max_lora_rank=max(8, prepared.cartridge.rank_h),
        enable_prompt_embeds=True,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=args.max_model_len,
        max_num_seqs=4,
        enforce_eager=True,
    )
    output = engine.generate(
        prepared.prompt(tokenizer, args.prompt),
        prepared.sampling_params(max_tokens=args.max_tokens),
        lora_request=prepared.lora_request(),
        use_tqdm=False,
    )[0]
    print(output.outputs[0].text)


def main() -> None:
    args = _parser().parse_args()
    if args.command == "inspect":
        _inspect(args.cartridge)
    elif args.command == "run":
        _run(args)


if __name__ == "__main__":
    main()
