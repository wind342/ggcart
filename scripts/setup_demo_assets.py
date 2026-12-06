"""One-command cross-platform asset fetcher for the `ggcart` quickstart demo.

Downloads:
1. Official prebuilt `ggml-org/llama.cpp` (`b13030`) shared libraries into `./bin/`
2. Official `Qwen/Qwen2.5-1.5B-Instruct-GGUF` (`qwen2.5-1.5b-instruct-q4_k_m.gguf`) into `./models/`
"""

from __future__ import annotations

from pathlib import Path
import platform
import shutil
import tarfile
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parent.parent
BIN_DIR = ROOT / "bin"
MODELS_DIR = ROOT / "models"
TAG = "b13030"

GGUF_URL = "https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/resolve/main/qwen2.5-1.5b-instruct-q4_k_m.gguf"


def _pick_llama_asset() -> str:
    sys_name = platform.system().lower()
    arch = platform.machine().lower()
    if sys_name == "windows":
        return f"llama-{TAG}-bin-win-vulkan-x64.zip"
    if sys_name == "darwin":
        if "arm" in arch or "aarch64" in arch:
            return f"llama-{TAG}-bin-macos-arm64.tar.gz"
        return f"llama-{TAG}-bin-macos-x64.tar.gz"
    return f"llama-{TAG}-bin-ubuntu-vulkan-x64.tar.gz"


def _download(url: str, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {url} -> {dst} ...")
    req = urllib.request.Request(url, headers={"User-Agent": "ggcart-setup/0.1"})
    with urllib.request.urlopen(req) as resp, open(dst, "wb") as out:
        shutil.copyfileobj(resp, out, length=1 << 20)


def main() -> None:
    BIN_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    asset_name = _pick_llama_asset()
    asset_url = f"https://github.com/ggml-org/llama.cpp/releases/download/{TAG}/{asset_name}"
    tmp_arc = ROOT / "tmp" / asset_name
    if not any(BIN_DIR.glob("*llama*")):
        _download(asset_url, tmp_arc)
        if asset_name.endswith(".zip"):
            with zipfile.ZipFile(tmp_arc) as z:
                z.extractall(BIN_DIR)
        else:
            with tarfile.open(tmp_arc, "r:gz") as tf:
                for m in tf.getmembers():
                    if m.isfile():
                        m.name = Path(m.name).name
                        tf.extract(m, BIN_DIR)
        tmp_arc.unlink(missing_ok=True)
        print(f"Extracted llama.cpp ({TAG}) runtime into {BIN_DIR}")
    else:
        print(f"llama.cpp runtime already present in {BIN_DIR}")

    gguf_dst = MODELS_DIR / "qwen2.5-1.5b-instruct-q4_k_m.gguf"
    if not gguf_dst.exists():
        _download(GGUF_URL, gguf_dst)
        print(f"Downloaded {gguf_dst.name} ({gguf_dst.stat().st_size / (1024*1024):.1f} MiB)")
    else:
        print(f"GGUF model already present: {gguf_dst}")

    print("\nReady! Run:\n  python ggcart_cli.py demo")


if __name__ == "__main__":
    main()
