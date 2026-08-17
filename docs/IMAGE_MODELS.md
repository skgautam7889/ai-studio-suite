# Image Models

Image Studio supports model profiles. Compatibility is machine-dependent.

## Intel macOS x86_64

The project intentionally exposes SDXL only because the compatible PyTorch stack is pinned to the 2.2.x line.

Recommended environment:

```env
DEFAULT_IMAGE_PROFILE=sdxl
FORCE_DEVICE=auto
ENABLE_MODEL_CPU_OFFLOAD=false
MAX_IMAGE_SIZE=1024
MAX_IMAGE_PIXELS=1048576
```

## Timing

The image service logs model loading/device transfer and inference timing. This is useful for separating first-run model download/load time from normal generation time.
