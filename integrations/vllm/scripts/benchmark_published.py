"""Evaluate all three published cartridges in one vLLM engine."""

from __future__ import annotations

import argparse
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import platform

import torch
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

from vllm_ggcart.benchmark_tasks import (
    eval_task1,
    native_probes,
    task1,
    task2,
    task3,
)
from vllm_ggcart.runtime import PreparedCartridge


INTEGRATION_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_MODEL_MANIFEST = INTEGRATION_ROOT / "results" / "published_model_manifest.json"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_model_snapshot(model: Path, manifest_path: Path) -> dict:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    recorded = []
    for expected in manifest["files"]:
        relative = expected["path"]
        path = model / relative
        if not path.is_file():
            raise FileNotFoundError(f"published model file is missing: {relative}")
        actual = {
            "path": relative,
            "bytes": path.stat().st_size,
            "sha256": sha256(path),
        }
        if actual != expected:
            raise ValueError(
                f"published model identity mismatch for {relative}: "
                f"expected {expected}, got {actual}"
            )
        recorded.append(actual)

    expected_safetensors = sorted(
        item["path"] for item in manifest["files"] if item["path"].endswith(".safetensors")
    )
    actual_safetensors = sorted(
        path.relative_to(model).as_posix() for path in model.rglob("*.safetensors")
    )
    if actual_safetensors != expected_safetensors:
        raise ValueError(
            "safetensors set does not match the frozen manifest: "
            f"expected {expected_safetensors}, got {actual_safetensors}"
        )

    return {
        "repo_id": manifest["repo_id"],
        "revision": manifest["revision"],
        "files": recorded,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--model-manifest", default=str(DEFAULT_MODEL_MANIFEST))
    parser.add_argument("--cartridges", default=str(REPOSITORY_ROOT / "cartridges"))
    parser.add_argument("--adapter-root", default=str(INTEGRATION_ROOT / "runtime_adapters"))
    parser.add_argument("--output", default=str(INTEGRATION_ROOT / "results" / "vllm_benchmark.json"))
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.75)
    args = parser.parse_args()

    model = Path(args.model).resolve()
    if not model.is_dir():
        raise ValueError("--model must name the local directory matching the frozen manifest")
    model_provenance = verify_model_snapshot(
        model, Path(args.model_manifest).resolve()
    )
    cartridge_root = Path(args.cartridges).resolve()
    adapter_root = Path(args.adapter_root).resolve()
    specs = [
        ("T1_json_iot", task1()[1], eval_task1, 32),
        ("T2_incident_route", task2()[1], lambda p, g: p.strip() == g.strip(), 12),
        ("T3_symbolic_ops", task3()[1], lambda p, g: p.strip() == g.strip(), 8),
    ]
    prepared = {
        name: PreparedCartridge.prepare(
            cartridge_root / f"{name}.ggcart",
            adapter_root,
            model=model,
            lora_id=index,
        )
        for index, (name, _, _, _) in enumerate(specs, start=1)
    }
    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
    engine = LLM(
        model=str(model),
        enable_lora=True,
        max_loras=3,
        max_cpu_loras=3,
        max_lora_rank=8,
        enable_prompt_embeds=True,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=2048,
        max_num_seqs=4,
        enforce_eager=True,
    )

    native_params = SamplingParams(max_tokens=12, temperature=0.0, seed=0)
    native_before = [
        out.outputs[0].text
        for out in engine.generate(native_probes(), native_params, use_tqdm=False)
    ]

    summary = {
        "schema_version": "vllm-ggcart-benchmark-v2",
        "provenance": {
            "model": model_provenance,
            "runtime": {
                "python": platform.python_version(),
                "torch": torch.__version__,
                "torch_cuda": torch.version.cuda,
                "transformers": version("transformers"),
                "vllm": version("vllm"),
            },
            "engine": {
                "max_model_len": 2048,
                "max_num_seqs": 4,
                "gpu_memory_utilization": args.gpu_memory_utilization,
                "enforce_eager": True,
            },
        },
    }
    for name, examples, evaluator, max_tokens in specs:
        cart = prepared[name]
        prompts = [cart.prompt(tokenizer, prompt) for prompt, _ in examples]
        params = [
            cart.sampling_params(max_tokens=max_tokens) for _ in examples
        ]
        requests = [cart.lora_request() for _ in examples]
        outputs = engine.generate(
            prompts,
            params,
            lora_request=requests,
            use_tqdm=False,
        )
        predictions = [output.outputs[0].text for output in outputs]
        passed = [
            evaluator(prediction, target)
            for prediction, (_, target) in zip(predictions, examples, strict=True)
        ]
        summary[name] = {
            "correct": sum(passed),
            "total": len(passed),
            "accuracy": sum(passed) / len(passed),
            "examples": [
                {
                    "prompt": prompt,
                    "target": target,
                    "prediction": prediction,
                    "correct": correct,
                }
                for (prompt, target), prediction, correct in zip(
                    examples, predictions, passed, strict=True
                )
            ],
        }

    native_after = [
        out.outputs[0].text
        for out in engine.generate(native_probes(), native_params, use_tqdm=False)
    ]
    summary["native_retention"] = {
        "exact_match": native_before == native_after,
        "before": native_before,
        "after": native_after,
    }

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        name: data["accuracy"]
        for name, data in summary.items()
        if name.startswith("T")
    }, indent=2))
    print(f"native_exact_retention={summary['native_retention']['exact_match']}")


if __name__ == "__main__":
    main()
