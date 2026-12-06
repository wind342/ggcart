# Verified environment

- Host: Windows with WSL2
- WSL distribution: Ubuntu 24.04.5 LTS
- Python: 3.12.3
- GPU: NVIDIA GeForce RTX 4060 Ti, 8,188 MiB
- NVIDIA driver exposed to WSL: 610.88
- PyTorch: 2.14.0+cu130
- vLLM: 0.34.0
- Model: Qwen/Qwen2.5-1.5B-Instruct
- Model revision: `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`
- BF16 `model.safetensors` SHA-256: `dd924a11b4c220f385b51ffa522daea7c9f3d850e31b162bb5661df483c6d3ee`
- Context: 2,048 tokens
- vLLM GPU memory utilization: 0.75
- Execution: eager mode, four concurrent sequences

The verified WSL distribution is named `vllm-ggcart`. Its virtual disk is
stored on the D drive; the Python environment is `/opt/vllm-ggcart/.venv`.
