# `ggcart` — 25 KB Hot-Swappable Capability Cartridges for 4-Bit GGUF Models (`llama.cpp`)

**Zero-intrusion, microsecond-swappable capability paths around untouched quantized `.gguf` models — requiring zero PyTorch at inference time and zero edits to `llama.cpp` C/C++ source code.**

<p align="center">
  <img src="assets/fig0_capability_plugin_bank.png" width="760" alt="Append-Only Capability-Path Bank"/>
</p>

## Why `ggcart`?

When running 4-bit quantized models (`Q4_K_M`, `Q2_K`, Hadamard quants) in [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp), internal LoRA adapters face three structural bottlenecks:
1. **Unmerged graph bloat & throughput loss**: Because low-bit GGUF weights cannot absorb FP16 LoRA deltas in-place without re-quantizing, `llama.cpp` (`build_lora_mm`) dynamically injects 6 extra `ggml` compute-graph nodes (`mul_mat` + `mul_mat` + `scale` + `add`) per adapted weight tensor on every decode step, and falls back from repacked CPU buffers / refuses `prism.hadamard` lookup tables.
2. **Catastrophic forgetting & native chat drift**: Sequentially training or merging shared LoRA weights overwrites earlier skills and silently degrades the base model's general chat, coding, and math capabilities.
3. **Storage overhead**: Even a modest rank-8 LoRA adapter spans megabytes per task.

Built on **Append-Only Capability Paths** (*Continual Learning by Append-Only Capability Paths*, Mian Wang, 2026) within the Training–Learning–Inference (TLI) framework, `ggcart` treats the quantized `.gguf` model $F_\theta$ as an **immutable black-box computation** ($\Delta\theta = 0$) and wraps each new skill as a self-contained input–output path:

$$Y_k(x) = H_{\psi_k}\!\left(F_\theta\!\left(P_{\phi_k}(x)\right)\right)$$

- **Input transformation $P_{\phi_k}$**: Continuous float prefix vectors injected directly ahead of discrete prompt tokens via `llama.cpp`'s native `llama_batch_ext_add_embd` mixed-batch C API (`src/llama-graph.cpp` `embd2` path).
- **Output transformation $H_{\psi_k}$**: Low-rank hidden-state residual readout consuming `llama_get_embeddings_ith(ctx, -1)` alongside `llama_get_logits_ith(ctx, -1)` on the exact same forward pass.
- **Standalone `.ggcart` binary cartridge**: ~`25 KB` per skill in `float16`. Three pre-trained `Qwen2.5-1.5B` cartridges (`85.7 KB` total) ship right inside `cartridges/` for instant testing.

---

## Benchmark Inside Official `llama.cpp` (`b13030`, `Qwen2.5-1.5B-Instruct Q4_K_M`, RTX 4060 Ti Vulkan)

All measurements below are executed live inside unmodified `llama.dll` (`b13030`) on `qwen2.5-1.5b-instruct-q4_k_m.gguf` (`1,065.6 MiB`). Full raw ledger: [`results/benchmark_summary.json`](results/benchmark_summary.json).

| Metric (measured inside `llama.cpp` `Q4_K_M`) | Zero-shot `Q4_K_M` | Sequential Shared GGUF LoRA (`rank-8`) | **`ggcart` Cartridge Bank (`P + H`)** |
|---|---:|---:|---:|
| **Disk Size** | `0 KB` | `2,436.5 KB` (`2.44 MB`) | **`24.5 – 36.5 KB` / cartridge** (`85.7 KB` for all 3 — **`85×` smaller / skill**) |
| **Trainable Parameters** | `0` | `622,592` | **`12,368 – 18,516` / cartridge** (`43,317` total) |
| **Task 1: IoT NL $\to$ Strict Compact JSON (`48` held-out)** | `0.00%` | `0.00%` *(was `97.92%`, wiped out after T2)* | **`100.00%`** (`48/48` exact JSON AST) |
| **Task 2: 6-Class Ops Incident Router (`48` unseen-domain)** | `0.00%` | `0.00%` *(was `100.0%`, wiped out after T3)* | **`70.83%`** |
| **Task 3: Unseen `@/#/$` Symbolic Math (`60` held-out pairs)** | `0.00%` | `38.33%` | **`55.00%`** |
| **Continual 3-Task Mean Accuracy** | `0.00%` | `12.78%` | **`75.28%`** (**`5.9×` higher**) |
| **Native 24-Prompt Greedy Exact Token Match** | `100.00%` | `37.50%` (`62.5%` altered) | **`100.00%`** (`0` tokens changed) |
| **Max Native Logit Drift** | `0.0` | `27.0312` | **`0.0`** (exact IEEE-754 identity) |
| **Decoding Throughput (`Vulkan RTX 4060 Ti`)** | `152.3 tok/s` | `96.7 tok/s` (`-43.5%` `build_lora_mm` penalty) | **`171.3 tok/s`** (**`1.77×` faster than GGUF LoRA**) |
| **Disk Load / Attach Latency** | — | `115.17 ms` | **`5.57 ms`** (**`20.7×` faster**; `<0.02 ms` in RAM) |

> **Zero quantization retraining needed**: All three `.ggcart` cartridges in `cartridges/` were trained in ~20s each on frozen BF16 `Qwen2.5-1.5B-Instruct` and plugged directly onto 4-bit `qwen2.5-1.5b-instruct-q4_k_m.gguf` inside `llama.cpp` without post-quantization recalibration.

---

## 30-Second Quickstart (Inference Requires Only `numpy`!)

```bash
git clone https://github.com/wind342/ggcart.git
cd ggcart
pip install -r requirements.txt

# Downloads official prebuilt llama.cpp (b13030) + Qwen2.5-1.5B-Instruct Q4_K_M GGUF
python scripts/setup_demo_assets.py

# Run the live 3-cartridge hot-swap showcase
python ggcart_cli.py demo
```

### Sample Output (`python ggcart_cli.py demo`)

```text
============================================================================
 GGUF Capability Cartridges Live Hot-Swap Demo (llama.cpp b13030 + Q4_K_M)
============================================================================

--- Slot 1: IoT JSON Compiler (12,433 params) ---
Prompt            : 'IoT>> Please switch C3 cooling unit to level 14 [critical priority]\nJSON>>'
Zero-shot Q4_K_M  : ' {\n  "action": "switch",\n  "device": "C3",\n  "unit": "cooling",\n  "level":'
Plugged .ggcart   : '{"z":"C3","d":"chiller","v":14,"u":1}'

--- Slot 2: Incident Router (12,368 params) ---
Prompt            : 'ALERT>> Primary Postgres replica WAL lag exceeded 940s on vault-svc shard\nROUTE>>'
Zero-shot Q4_K_M  : ' 10.10.10.'
Plugged .ggcart   : '<<SEV1|DB>>'

--- Slot 3: Unseen @/#/$ Ops (18,516 params) ---
Prompt            : 'CALC>> 13 @ 6 ='
Zero-shot Q4_K_M  : ' 136\n13 @'
Plugged .ggcart   : ' 33'

--- Unplugged Native Chat (100% Exact Original Q4_K_M) ---
量子隧穿效应是指在量子力学中，粒子通过经典力学认为不可能穿过某一障碍物的现象。
```

### Inspect or Run Individual `.ggcart` Cartridges

```bash
# Inspect binary cartridge header & parameter breakdown
python ggcart_cli.py inspect cartridges/T1_json_iot.ggcart

# Run a custom prompt with a plugged cartridge
python ggcart_cli.py run --cartridge cartridges/T1_json_iot.ggcart \
  --prompt "IoT>> Set boiler in zone D4 to 26 (urgent)\nJSON>>"

# Omit --cartridge to run the untouched native 4-bit GGUF model
python ggcart_cli.py run --prompt "<|im_start|>user\nWrite a Python lambda for cube.<|im_end|>\n<|im_start|>assistant\n"
```

---

## Reproducing Cartridge Training & LoRA Comparison from Scratch

To re-train all three `.ggcart` cartridges and the sequential shared GGUF LoRA comparator from scratch on GPU:

```bash
pip install -r requirements-train.txt
python src/train_and_benchmark.py
```

---

## Repository Structure

```text
ggcart/
├── ggcart_cli.py                 # Standalone zero-PyTorch CLI (inspect / run / demo)
├── cartridges/                   # Pre-trained Qwen2.5-1.5B skill cartridges (85.7 KB total)
│   ├── T1_json_iot.ggcart        #   24.7 KB — IoT NL -> strict compact JSON compiler
│   ├── T2_incident_route.ggcart  #   24.5 KB — 6-class ops alert router
│   └── T3_symbolic_ops.ggcart    #   36.5 KB — Unseen @/#/$ symbolic arithmetic
├── src/
│   ├── llama_cpp_bridge.py       # ABI-exact ctypes wrapper over official llama.cpp C API
│   ├── cartridge.py              # Binary .ggcart serializer & readout applier
│   ├── gguf_lora_export.py       # Pure-Python GGUF v3 LoRA adapter writer for comparison
│   ├── tasks.py                  # Deterministic train/test splits & native retention probes
│   └── train_and_benchmark.py    # End-to-end GPU path trainer + llama.cpp Q4_K_M benchmark
├── scripts/
│   └── setup_demo_assets.py      # Cross-platform fetcher for llama.cpp b13030 + Q4_K_M GGUF
└── results/
    └── benchmark_summary.json    # Complete measured accuracy, drift, size, and tok/s ledger
```

---

## References & Companion Releases

- **Method Paper**: Mian Wang (2026). *Continual Learning by Append-Only Capability Paths*. Preprint & Pythia-1B plug-in bank: [huggingface.co/wind342/pythia-1b-append-only-capability-paths](https://huggingface.co/wind342/pythia-1b-append-only-capability-paths)
- **Foundational Framework (TLI)**: Mian Wang (2026). *Unified Dynamics of Training, Learning, and Inference in Neural Networks*. [arXiv:2611.01345](https://arxiv.org/abs/2611.01345)
- **Algebraic Generalization & Grokking**: Mian Wang (2026). *Algebraic Generalization through Coherent Bridges: Grokking as a Delayed Regime*. [arXiv:2612.03180](https://arxiv.org/abs/2612.03180)

## License

Apache-2.0
