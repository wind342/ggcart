# Reference environment

The committed cartridges and benchmark ledger were produced with:

- Python 3.12.10
- NumPy 2.2.6
- PyTorch 2.13.0+cu132
- Transformers 4.48.3
- Safetensors 0.5.2
- `llama.cpp` b13030
- NVIDIA RTX 4060 Ti 8 GB, driver 610.88
- Windows x86-64, Vulkan inference

`requirements.lock` and `requirements-train.lock` pin the direct Python
dependencies used by the inference and training paths. They are not presented
as a complete transitive `pip freeze`.
