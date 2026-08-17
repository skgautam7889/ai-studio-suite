from __future__ import annotations

import platform
import shutil
import subprocess
import sys
from importlib import metadata
from importlib.util import find_spec


PACKAGES = [
    "fastapi",
    "uvicorn",
    "pydantic",
    "pydantic-settings",
    "httpx",
    "python-multipart",
    "beautifulsoup4",
    "ddgs",
    "Pillow",
    "numpy",
    "torch",
    "diffusers",
    "transformers",
    "accelerate",
    "safetensors",
    "sentencepiece",
    "protobuf",
]


def yes_no(value: bool) -> str:
    return "Yes" if value else "No"


def is_intel_mac() -> bool:
    return platform.system() == "Darwin" and platform.machine() == "x86_64"


def version_of(name: str) -> str:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return "NOT INSTALLED"


def main() -> None:
    print("AI Studio Suite Pro 4 - system & package check")
    print("=" * 64)
    print(f"Python: {sys.version.split()[0]}")
    print(f"Executable: {sys.executable}")
    print(f"Platform: {platform.platform()}")
    print(f"Architecture: {platform.machine()}")
    print(f"Ollama executable: {shutil.which('ollama') or 'Not found'}")
    print(f"Git executable: {shutil.which('git') or 'Not found'}")
    print()

    print("Installed package versions")
    print("-" * 64)
    missing = []
    for package in PACKAGES:
        version = version_of(package)
        if version == "NOT INSTALLED":
            missing.append(package)
        print(f"{package:20} {version}")
    print()

    print("Dependency consistency (pip check)")
    print("-" * 64)
    result = subprocess.run(
        [sys.executable, "-m", "pip", "check"],
        capture_output=True,
        text=True,
        check=False,
    )
    output = (result.stdout or result.stderr or "").strip()
    print(output or "No broken requirements found.")
    print()

    intel_mac = is_intel_mac()
    if intel_mac:
        print("Compatibility mode: Intel macOS x86_64")
        print("  Expected PyTorch: 2.2.2")
        print("  Expected NumPy: 1.x")
        print("  Expected Diffusers: 0.30.3")
        print("  Expected Transformers: 4.44.2")
        print("  Expected Accelerate: 0.34.2")
        print("  Local image profile: SDXL")
        print()

    if find_spec("numpy") is not None:
        import numpy as np

        major = int(np.__version__.split(".", 1)[0])
        if intel_mac and major >= 2:
            print("ERROR: NumPy 2.x is incompatible with the pinned Intel-mac PyTorch stack.")
            print("Fix: python -m pip install --force-reinstall 'numpy>=1.26,<2'")
            print()

    try:
        import torch

        print("Accelerator check")
        print("-" * 64)
        print(f"PyTorch: {torch.__version__}")
        print(f"CUDA available: {yes_no(torch.cuda.is_available())}")
        if torch.cuda.is_available():
            print(f"CUDA device: {torch.cuda.get_device_name(0)}")
            props = torch.cuda.get_device_properties(0)
            print(f"CUDA VRAM: {props.total_memory / 1024**3:.1f} GB")

        mps_available = bool(
            hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
        )
        print(f"Apple MPS available: {yes_no(mps_available)}")
        selected = "CUDA" if torch.cuda.is_available() else "Apple MPS" if mps_available else "CPU"
        print(f"Automatic image device: {selected}")
        if selected == "CPU":
            print("Warning: diffusion image generation will be slow on CPU.")
        print()
    except Exception as error:
        print("ERROR: PyTorch import failed:")
        print(error)
        print()

    try:
        import diffusers
        import transformers
        import accelerate

        print("AI library imports")
        print("-" * 64)
        print(f"Diffusers import: OK ({diffusers.__version__})")
        print(f"Transformers import: OK ({transformers.__version__})")
        print(f"Accelerate import: OK ({accelerate.__version__})")
        print()
    except Exception as error:
        print("ERROR: AI library import failed:")
        print(error)
        print()

    if missing:
        print("Missing packages:", ", ".join(missing))
        print("Run: python -m pip install -r requirements.txt")
    elif result.returncode == 0:
        print("RESULT: Package installation looks consistent.")
    else:
        print("RESULT: Fix the dependency issues shown by pip check before running the app.")

    print()
    print("Next:")
    print("  ollama list")
    print("  ./run.sh")
    print("  open http://127.0.0.1:8000")


if __name__ == "__main__":
    main()
