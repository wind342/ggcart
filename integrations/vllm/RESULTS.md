# vLLM backend results

The three byte-identical published cartridges were evaluated in one vLLM
0.34.0 engine on Qwen2.5-1.5B-Instruct BF16 revision
`989aa7980e4cf806f80c7fef2b1adb7bc71aa306`. The task fixtures match the
original repository exactly. The model and tokenizer file hashes are archived
in `results/published_model_manifest.json` and copied into the benchmark
ledger.

| Cartridge | Correct | Total | Accuracy | llama.cpp Q4_K_M reference |
|---|---:|---:|---:|---:|
| T1 JSON IoT | 48 | 48 | 100.00% | 100.00% |
| T2 incident routing | 39 | 48 | 81.25% | 70.83% |
| T3 symbolic operations | 35 | 60 | 58.33% | 55.00% |

The BF16 and Q4_K_M runs use different numerical backends; the comparison
tests portability of the capability path, not numerical identity between
backends.

Four native prompts were generated before loading the cartridge bank and
again after all three cartridges had run. The unplugged outputs matched
exactly in all four cases.

Machine-readable prompts, targets, predictions, and decisions are stored in
`results/vllm_benchmark.json`.

`scripts/verify_release.py` regenerates every fixture and recomputes all 156
decisions from prediction and target. Stored Boolean decisions are checked but
are not used as the source of truth.
