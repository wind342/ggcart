---
license: apache-2.0
base_model:
- Qwen/Qwen2.5-1.5B-Instruct
base_model_relation: adapter
tags:
- gguf
- llama-cpp
- qwen2
- continual-learning
- peft
- capability-cartridge
- hot-swappable
- arxiv:2611.01345
- arxiv:2612.03180
---

# ggcart: 25 KB capability cartridges for Qwen2.5-1.5B Q4_K_M

`ggcart` adds task-specific capability paths around an untouched 4-bit GGUF
model. Each cartridge contains an input transformation `P` and an output
readout `H`:

\[
Y_k(x)=H_{\psi_k}(F_\theta(P_{\phi_k}(x))),\qquad \Delta\theta=0.
\]

The base GGUF remains byte-identical. Removing a cartridge restores the native
model with zero measured logit drift.

## Files

| Cartridge | Capability | Size | Parameters |
|---|---|---:|---:|
| `T1_json_iot.ggcart` | IoT language to compact JSON | 24.9 KB | 12,433 |
| `T2_incident_route.ggcart` | Six-class incident routing | 24.7 KB | 12,368 |
| `T3_symbolic_ops.ggcart` | Held-out symbolic arithmetic | 36.7 KB | 18,516 |

The three-cartridge bank is 86.39 KB. The matched sequential rank-8 GGUF LoRA
comparator is 2,436.47 KB.

## Results in unmodified llama.cpp b13030

Base model: `Qwen2.5-1.5B-Instruct Q4_K_M`  
Hardware: RTX 4060 Ti 8 GB, Vulkan

| Measure | Native | Sequential LoRA | ggcart bank |
|---|---:|---:|---:|
| Three-task mean | 0.00% | 12.78% | **75.28%** |
| Native 24-prompt exact retention | 100.00% | 37.50% | **100.00%** |
| Maximum native logit drift | 0.0 | 27.0312 | **0.0** |
| Matched median decode rate | 217.945 tok/s | 212.193 tok/s | **214.701 tok/s** |

The runtime benchmark uses the same prompt and fixed 64-token decode stream,
two warm-up runs, and nine measured runs in all modes.

## Run

```bash
git clone https://github.com/wind342/ggcart.git
cd ggcart
pip install -r requirements.lock
python scripts/setup_demo_assets.py
python ggcart_cli.py demo
```

Inference requires NumPy only. No PyTorch runtime and no `llama.cpp` source
patch are required.

## Compatibility

These cartridges target the recorded `Qwen2.5-1.5B-Instruct Q4_K_M` GGUF and
`llama.cpp` b13030. Cartridge selection is task-aware. File and payload hashes
are included with the release.

## Source and method

- Source: https://github.com/wind342/ggcart
- Method release: https://huggingface.co/wind342/pythia-1b-append-only-capability-paths
- TLI framework: https://arxiv.org/abs/2611.01345
