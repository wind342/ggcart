"""Verify the committed ggcart release assets and numerical ledgers."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cartridge import CapabilityCartridge  # noqa: E402

BASE_SHA256 = "6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e"
EXPECTED_ACCURACY = {
    "T1_json_iot": 1.0,
    "T2_incident_route": 0.7083,
    "T3_symbolic_ops": 0.55,
    "mean_3task": 0.7528,
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    release_hashes = {}
    for line in (ROOT / "RELEASE_SHA256SUMS.txt").read_text(
        encoding="ascii"
    ).splitlines():
        digest, rel = line.split(maxsplit=1)
        release_hashes[rel] = digest
    for rel, digest in release_hashes.items():
        path = ROOT / rel
        if not path.is_file() or sha256(path) != digest:
            raise SystemExit(f"FAIL: release SHA-256 mismatch for {rel}")

    expected_hashes = {}
    for line in (ROOT / "CARTRIDGE_SHA256SUMS.txt").read_text(encoding="ascii").splitlines():
        digest, rel = line.split(maxsplit=1)
        expected_hashes[rel] = digest

    cards = sorted((ROOT / "cartridges").glob("*.ggcart"))
    if len(cards) != 3:
        raise SystemExit(f"FAIL: expected 3 cartridges, found {len(cards)}")
    for path in cards:
        rel = path.relative_to(ROOT).as_posix()
        if expected_hashes.get(rel) != sha256(path):
            raise SystemExit(f"FAIL: SHA-256 mismatch for {rel}")
        card = CapabilityCartridge.load(path)
        if card.metadata.get("base_gguf_sha256") != BASE_SHA256:
            raise SystemExit(f"FAIL: base-model binding missing for {rel}")
        if card.metadata.get("llama_cpp_build") != "b13030":
            raise SystemExit(f"FAIL: llama.cpp build binding missing for {rel}")

    summary = json.loads((ROOT / "results" / "benchmark_summary.json").read_text(encoding="utf-8"))
    if summary["accuracy_in_llamacpp_q4_k_m"]["append_only_ggcart_bank"] != EXPECTED_ACCURACY:
        raise SystemExit("FAIL: benchmark accuracy anchors changed")
    inv = summary["invariance_and_native_retention"]
    if inv["ggcart_prior_path_max_logit_drift"] != 0.0 or inv["ggcart_unplugged_native_max_logit_drift"] != 0.0:
        raise SystemExit("FAIL: zero-drift anchors changed")
    if not summary["gguf_sha256_identical"] or summary["gguf_sha256_before"] != BASE_SHA256:
        raise SystemExit("FAIL: base GGUF identity anchors changed")

    runtime = json.loads((ROOT / "results" / "runtime_benchmark_matched.json").read_text(encoding="utf-8"))
    if runtime["measured_runs"] != 9 or runtime["decode_tokens_per_run"] != 64:
        raise SystemExit("FAIL: matched runtime protocol changed")
    for key in ("native_q4_k_m", "ggcart_t1", "sequential_lora_final"):
        if len(runtime[key]["decode_tok_per_sec_runs"]) != 9:
            raise SystemExit(f"FAIL: incomplete runtime ledger for {key}")

    print(
        "PASS: llama.cpp cartridges, accuracy/invariance anchors, and matched runtime ledger verified",
        flush=True,
    )
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "integrations" / "vllm" / "scripts" / "verify_release.py"),
        ],
        check=True,
    )


if __name__ == "__main__":
    main()
