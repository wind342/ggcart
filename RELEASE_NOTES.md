# ggcart v0.1.0

This release packages three hot-swappable capability cartridges for an
untouched `Qwen2.5-1.5B-Instruct Q4_K_M` GGUF model running through official
`llama.cpp` b13030.

## Included cartridges

- `T1_json_iot.ggcart` — IoT natural language to compact JSON
- `T2_incident_route.ggcart` — six-class incident routing
- `T3_symbolic_ops.ggcart` — held-out symbolic arithmetic pairs

Each cartridge contains a SHA-256 checksum over its tensor payload and metadata
binding it to the recorded base GGUF hash and `llama.cpp` build. File-level
hashes are listed in `CARTRIDGE_SHA256SUMS.txt`.

## Measured results

- Cartridge bank accuracy: `100.00% / 70.83% / 55.00%` across the three tasks
- Continual three-task mean: `75.28%`
- Unplugged native output retention: `100.00%`
- Maximum unplugged native logit drift: `0.0`
- Total cartridge bank: `86.39 KB`; shared rank-8 LoRA comparator: `2,436.47 KB`
- Matched decode median: native `217.945`, ggcart `214.701`, LoRA `212.193` tok/s

The matched runtime comparison uses the same prompt, the same fixed 64-token
decode stream, two warm-up runs, and nine measured runs in every mode.
