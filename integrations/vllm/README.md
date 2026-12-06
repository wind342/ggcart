# vLLM Capability Cartridges

This integration executes compact append-only capability paths around an
untouched vLLM backbone:

\[
Y_k(x)=H_{\psi_k}(F_\theta(P_{\phi_k}(x))),\qquad \Delta\theta=0.
\]

It is the vLLM backend for the published root-level `.ggcart` artifacts. The
three cartridge files are consumed byte-for-byte: their headers, tensor
payloads, payload checksums, and complete-file SHA-256 values are identical to
the files used by the `llama.cpp` backend. Only the runtime backend differs.

## Mapping to vLLM

- `P`: vLLM mixed `prompt_embeds`, supplied per request before the discrete
  prompt tokens.
- `H`: a request-scoped adapter attached only to `lm_head`.  Its weights are
  the cartridge's exact `A` and sparse `V`; no transformer layer receives an
  adapter.
- `b`: vLLM request-level `logit_bias` on the cartridge's active tokens.
- unplugged request: no prefix, no output adapter, no bias; the backbone path
  is the native vLLM path.

The compact `.ggcart` remains the authoritative artifact.  Because vLLM's
current adapter loader expects a dense output matrix, the runtime materializes
a disposable dense `lm_head` carrier whose inactive rows are exactly zero.
Qwen2 does not advertise its output embedding in vLLM 0.34's default adapter
map, so this package registers an external Qwen2 class that adds only that
declaration.  The forward pass and checkpoint loader remain inherited from
vLLM's Qwen2 implementation.

## Environment

The verified local environment is Ubuntu 24.04 under WSL2 with:

- NVIDIA GeForce RTX 4060 Ti 8 GB
- Python 3.12
- PyTorch 2.14.0+cu130
- vLLM 0.34.0

## Commands

```bash
source /opt/vllm-ggcart/.venv/bin/activate
cd integrations/vllm
pip install -e .

vllm-ggcart inspect ../../cartridges/T1_json_iot.ggcart

MODEL_DIR=/path/to/Qwen2.5-1.5B-Instruct
vllm-ggcart run \
  --model "$MODEL_DIR" \
  --cartridge ../../cartridges/T1_json_iot.ggcart \
  --prompt $'IoT>> Set chiller in zone A1 to 20 (urgent)\nJSON>>'

python scripts/benchmark_published.py --model "$MODEL_DIR"
python scripts/verify_release.py
```

The benchmark first verifies the local model directory against the frozen
Hugging Face revision and every file hash in
`results/published_model_manifest.json`. The release verifier regenerates the
registered fixtures and recomputes all 156 decisions directly from each
prediction and target; it does not trust the stored `correct` fields.

The run command uses conservative defaults for an 8 GB GPU: 2,048-token
context, four concurrent sequences, eager execution, and 75% vLLM memory use.

## Verified result

The live BF16 run produced `100.00% / 81.25% / 58.33%` on the three
published test sets and exact unplugged native retention. See `RESULTS.md` and
`results/vllm_benchmark.json`.
