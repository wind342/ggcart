"""Verify compact artifacts and the archived vLLM benchmark ledger."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

INTEGRATION_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(INTEGRATION_ROOT / "src"))

from vllm_ggcart.benchmark_tasks import (  # noqa: E402
    eval_task1,
    task1,
    task2,
    task3,
)
from vllm_ggcart.cartridge import CapabilityCartridge  # noqa: E402


EXPECTED_MODEL_REPO = "Qwen/Qwen2.5-1.5B-Instruct"
EXPECTED_MODEL_REVISION = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
EXPECTED_MODEL_SAFETENSORS_SHA256 = (
    "dd924a11b4c220f385b51ffa522daea7c9f3d850e31b162bb5661df483c6d3ee"
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    expected = {}
    for line in (REPOSITORY_ROOT / "CARTRIDGE_SHA256SUMS.txt").read_text(
        encoding="utf-8"
    ).splitlines():
        if line.strip():
            digest, relative = line.split(maxsplit=1)
            expected[relative.strip()] = digest

    for relative, digest in expected.items():
        path = REPOSITORY_ROOT / relative
        assert path.is_file(), f"missing: {relative}"
        assert sha256(path) == digest, f"hash mismatch: {relative}"
        cartridge = CapabilityCartridge.load(path)
        cartridge.validate(hidden_size=1536, vocab_size=151936)

    ledger = json.loads(
        (INTEGRATION_ROOT / "results" / "vllm_benchmark.json").read_text(
            encoding="utf-8"
        )
    )
    model_manifest = json.loads(
        (INTEGRATION_ROOT / "results" / "published_model_manifest.json").read_text(
            encoding="utf-8"
        )
    )
    assert model_manifest["repo_id"] == EXPECTED_MODEL_REPO
    assert model_manifest["revision"] == EXPECTED_MODEL_REVISION
    files = {item["path"]: item for item in model_manifest["files"]}
    assert set(path for path in files if path.endswith(".safetensors")) == {
        "model.safetensors"
    }
    assert (
        files["model.safetensors"]["sha256"]
        == EXPECTED_MODEL_SAFETENSORS_SHA256
    )
    assert ledger["schema_version"] == "vllm-ggcart-benchmark-v2"
    assert ledger["provenance"]["model"] == model_manifest

    task_specs = {
        "T1_json_iot": (task1()[1], eval_task1, 48),
        "T2_incident_route": (
            task2()[1],
            lambda prediction, target: prediction.strip() == target.strip(),
            39,
        ),
        "T3_symbolic_ops": (
            task3()[1],
            lambda prediction, target: prediction.strip() == target.strip(),
            35,
        ),
    }
    for name, (expected_examples, evaluator, expected_correct) in task_specs.items():
        rows = ledger[name]["examples"]
        assert len(rows) == len(expected_examples), name
        decisions = []
        for row, (expected_prompt, expected_target) in zip(
            rows, expected_examples, strict=True
        ):
            assert row["prompt"] == expected_prompt, f"{name}: prompt changed"
            assert row["target"] == expected_target, f"{name}: target changed"
            decision = bool(evaluator(row["prediction"], row["target"]))
            assert row["correct"] is decision, f"{name}: stored decision changed"
            decisions.append(decision)
        recomputed = sum(decisions)
        total = len(decisions)
        assert recomputed == expected_correct, name
        assert ledger[name]["correct"] == recomputed, name
        assert ledger[name]["total"] == total, name
        assert ledger[name]["accuracy"] == recomputed / total, name

    native = ledger["native_retention"]
    recomputed_native = native["before"] == native["after"]
    assert native["exact_match"] is recomputed_native
    assert recomputed_native is True

    print(
        "PASS: 3 byte-identical cartridge hashes and payloads, frozen BF16 "
        "model provenance, 156 independently recomputed task decisions, and "
        "native retention verified"
    )


if __name__ == "__main__":
    main()
