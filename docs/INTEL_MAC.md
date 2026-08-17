# Intel macOS x86_64 Notes

This project includes an Intel-mac dependency branch in `requirements.txt`:

```text
numpy>=1.26,<2
torch==2.2.2
diffusers==0.30.3
transformers==4.44.2
accelerate==0.34.2
```

Create a fresh virtual environment when switching to this project. Do not reuse an environment containing NumPy 2.x or newer Diffusers packages with the pinned PyTorch 2.2.2 stack.

Use:

```bash
python scripts/check_system.py
python -m pip check
```

For image generation, use the SDXL profile and start with small tests (512×512 / 10 steps) before 1024×1024 generation.
