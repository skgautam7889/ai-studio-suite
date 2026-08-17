from __future__ import annotations

import gc
import inspect
import math
import platform
import secrets
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
from diffusers import DiffusionPipeline

from app.config import Settings
from app.schemas import GenerateImageRequest, ImageModelProfile, ImagePromptPlan, ImageRecord


class ImageModelService:
    """One-at-a-time lazy image model manager with multiple selectable profiles."""

    PROFILES: dict[str, ImageModelProfile] = {
        "ovis": ImageModelProfile(
            key="ovis",
            label="Ovis Image 7B",
            model_id="AIDC-AI/Ovis-Image-7B",
            description="Balanced general image model with unusually strong text rendering and layout fidelity.",
            recommended_for="Logos, banners, posters, UI graphics, products, people and general image generation.",
            default_steps=50,
            default_guidance=5.0,
            gated=False,
            heavy=True,
        ),
        "qwen2512": ImageModelProfile(
            key="qwen2512",
            label="Qwen Image 2512",
            model_id="Qwen/Qwen-Image-2512",
            description="High-quality large image model with strong realism, prompt following and text rendering.",
            recommended_for="Highest-quality people, objects, scenes, branded graphics, posters and typography when hardware permits.",
            default_steps=50,
            default_guidance=4.0,
            gated=False,
            heavy=True,
        ),
        "flux_schnell": ImageModelProfile(
            key="flux_schnell",
            label="FLUX.1 Schnell",
            model_id="black-forest-labs/FLUX.1-schnell",
            description="Fast 1-4 step general-purpose generator with strong prompt following.",
            recommended_for="Fast drafts, general illustrations and photo-like scenes.",
            default_steps=4,
            default_guidance=0.0,
            gated=True,
            heavy=True,
        ),
        "sdxl": ImageModelProfile(
            key="sdxl",
            label="Stable Diffusion XL Base",
            model_id="stabilityai/stable-diffusion-xl-base-1.0",
            description="Mature fallback model with broad Diffusers compatibility and lower resource needs than newer large models.",
            recommended_for="General images on systems that cannot run Ovis/Qwen/FLUX comfortably.",
            default_steps=30,
            default_guidance=6.5,
            gated=False,
            heavy=False,
        ),
    }

    SIZE_PRESETS: dict[str, tuple[int, int]] = {
        "1:1": (1024, 1024),
        "16:9": (1344, 768),
        "9:16": (768, 1344),
        "4:3": (1152, 864),
        "3:4": (864, 1152),
        "3:2": (1216, 832),
        "2:3": (832, 1216),
        "4:1": (1536, 384),
        "3:1": (1536, 512),
    }

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.pipeline: Any | None = None
        self.active_profile: str | None = None
        self.active_model_id: str | None = None
        self._model_lock = threading.RLock()
        self._generation_lock = threading.Lock()
        self.device = self._detect_device()
        self._using_cpu_offload = False

    @property
    def is_loaded(self) -> bool:
        return self.pipeline is not None

    def _is_intel_mac(self) -> bool:
        return platform.system() == "Darwin" and platform.machine() == "x86_64"

    def _compatible_profile_keys(self) -> set[str]:
        # Official PyTorch macOS x86_64 wheels stop at the 2.2.x line.
        # Newer image pipelines such as Ovis/Qwen Image require a newer
        # PyTorch/Diffusers stack, so Intel Macs intentionally use SDXL.
        if self._is_intel_mac():
            return {"sdxl"}
        return set(self.PROFILES)

    def list_profiles(self) -> list[ImageModelProfile]:
        compatible = self._compatible_profile_keys()
        return [profile for key, profile in self.PROFILES.items() if key in compatible]

    def resolve_profile(self, requested: str | None) -> ImageModelProfile:
        compatible = self._compatible_profile_keys()
        default_key = self.settings.default_image_profile
        if default_key not in compatible:
            default_key = "sdxl" if "sdxl" in compatible else next(iter(compatible))

        key = requested or default_key
        profile = self.PROFILES.get(key)
        if profile is None:
            raise ValueError(
                f"Unknown image model profile '{key}'. Available: {', '.join(sorted(compatible))}"
            )
        if key not in compatible:
            raise ValueError(
                f"Image profile '{key}' is not supported on this machine. "
                f"Compatible profiles: {', '.join(sorted(compatible))}. "
                "On Intel macOS x86_64 use the SDXL profile."
            )
        return profile

    def _detect_device(self) -> str:
        forced = self.settings.force_device
        if forced != "auto":
            if forced == "cuda" and not torch.cuda.is_available():
                raise RuntimeError("FORCE_DEVICE=cuda, but CUDA is unavailable")
            if forced == "mps" and not (
                hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
            ):
                raise RuntimeError("FORCE_DEVICE=mps, but Apple MPS is unavailable")
            return forced
        if torch.cuda.is_available():
            return "cuda"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
        return "cpu"

    def _dtype_for_profile(self, profile: ImageModelProfile) -> torch.dtype:
        if self.device == "cpu":
            return torch.float32
        if self.device == "mps":
            return torch.float16
        # Ovis and Qwen are documented with BF16; recent NVIDIA GPUs generally support it.
        if profile.key in {"ovis", "qwen2512", "flux_schnell"}:
            if hasattr(torch.cuda, "is_bf16_supported") and torch.cuda.is_bf16_supported():
                return torch.bfloat16
        return torch.float16

    def _load_pipeline(self, profile: ImageModelProfile) -> None:
        if self.pipeline is not None and self.active_profile == profile.key:
            return

        with self._model_lock:
            if self.pipeline is not None and self.active_profile == profile.key:
                return

            if self.pipeline is not None:
                self.unload()

            dtype = self._dtype_for_profile(profile)
            print(f"[ImageModel] Loading profile={profile.key} model={profile.model_id}")
            print(f"[ImageModel] device={self.device} dtype={dtype}")

            load_options: dict[str, Any] = {
                "torch_dtype": dtype,
                "use_safetensors": True,
            }
            if self.settings.hf_token:
                load_options["token"] = self.settings.hf_token

            load_started = time.perf_counter()
            self.pipeline = DiffusionPipeline.from_pretrained(profile.model_id, **load_options)
            print(f"[Timing] from_pretrained: {time.perf_counter() - load_started:.2f}s")
            self.pipeline.set_progress_bar_config(disable=False)

            self._using_cpu_offload = False
            if (
                self.device == "cuda"
                and self.settings.enable_model_cpu_offload
                and hasattr(self.pipeline, "enable_model_cpu_offload")
            ):
                self.pipeline.enable_model_cpu_offload()
                self._using_cpu_offload = True
            else:
                transfer_started = time.perf_counter()
                self.pipeline.to(self.device)
                print(f"[Timing] pipeline.to({self.device}): {time.perf_counter() - transfer_started:.2f}s")

            # VAE slicing can reduce memory. Attention slicing is intentionally skipped
            # on MPS because it can make generation substantially slower.
            method_names = ["enable_vae_slicing"]
            if self.device != "mps":
                method_names.append("enable_attention_slicing")
            for method_name in method_names:
                method = getattr(self.pipeline, method_name, None)
                if callable(method):
                    try:
                        method()
                    except Exception:
                        pass

            self.active_profile = profile.key
            self.active_model_id = profile.model_id
            print("[ImageModel] Loaded successfully")

    def unload(self) -> None:
        with self._model_lock:
            if self.pipeline is not None:
                try:
                    self.pipeline.to("cpu")
                except Exception:
                    pass
            self.pipeline = None
            self.active_profile = None
            self.active_model_id = None
            self._using_cpu_offload = False
            self._clear_device_cache()

    def _pipeline_supports(self, argument: str) -> bool:
        if self.pipeline is None:
            return False
        try:
            return argument in inspect.signature(self.pipeline.__call__).parameters
        except Exception:
            return False

    @staticmethod
    def _align(value: int, multiple: int = 16) -> int:
        return max(256, value - (value % multiple))

    def _fit_limits(self, width: int, height: int) -> tuple[int, int]:
        scale = 1.0
        if width > self.settings.max_image_size or height > self.settings.max_image_size:
            scale = min(
                scale,
                self.settings.max_image_size / width,
                self.settings.max_image_size / height,
            )
        pixels = width * height
        if pixels > self.settings.max_image_pixels:
            scale = min(scale, math.sqrt(self.settings.max_image_pixels / pixels))
        if scale < 1.0:
            width, height = int(width * scale), int(height * scale)
        return self._align(width), self._align(height)

    def _dimensions(
        self,
        request: GenerateImageRequest,
        plan: ImagePromptPlan,
    ) -> tuple[int, int]:
        if request.width is not None and request.height is not None:
            return self._fit_limits(request.width, request.height)
        return self._fit_limits(*self.SIZE_PRESETS.get(plan.aspect_ratio, (1024, 1024)))

    def _generation_values(
        self,
        profile: ImageModelProfile,
        request: GenerateImageRequest,
        plan: ImagePromptPlan,
    ) -> tuple[int, int, int, float, int]:
        width, height = self._dimensions(request, plan)
        steps = request.steps if request.steps is not None else profile.default_steps
        guidance = (
            request.guidance_scale
            if request.guidance_scale is not None
            else profile.default_guidance
        )

        if profile.key == "flux_schnell":
            steps = min(max(steps, 1), 4)
            guidance = 0.0
        elif profile.key == "sdxl":
            steps = min(max(steps, 10), 60)
            guidance = min(max(guidance, 1.0), 12.0)
        elif profile.key in {"ovis", "qwen2512"}:
            steps = min(max(steps, 20), 70)
            guidance = min(max(guidance, 1.0), 10.0)

        seed = request.seed if request.seed is not None else secrets.randbelow(2_147_483_647)
        return width, height, steps, guidance, seed

    def _generator(self, seed: int) -> torch.Generator:
        generator_device = "cpu"
        if self.device == "cuda" and not self._using_cpu_offload:
            generator_device = "cuda"
        return torch.Generator(device=generator_device).manual_seed(seed)

    def _pipeline_args(
        self,
        profile: ImageModelProfile,
        plan: ImagePromptPlan,
        *,
        width: int,
        height: int,
        steps: int,
        guidance: float,
        seed: int,
    ) -> dict[str, Any]:
        args: dict[str, Any] = {
            "prompt": plan.prompt,
            "width": width,
            "height": height,
            "num_inference_steps": steps,
            "generator": self._generator(seed),
        }
        if self._pipeline_supports("num_images_per_prompt"):
            args["num_images_per_prompt"] = 1

        if profile.key == "qwen2512":
            if self._pipeline_supports("negative_prompt"):
                args["negative_prompt"] = plan.negative_prompt or " "
            if self._pipeline_supports("true_cfg_scale"):
                args["true_cfg_scale"] = guidance
            return args

        if profile.key == "flux_schnell":
            if self._pipeline_supports("guidance_scale"):
                args["guidance_scale"] = 0.0
            if self._pipeline_supports("max_sequence_length"):
                args["max_sequence_length"] = 256
            return args

        if self._pipeline_supports("guidance_scale"):
            args["guidance_scale"] = guidance
        if plan.negative_prompt and guidance > 1.0 and self._pipeline_supports("negative_prompt"):
            args["negative_prompt"] = plan.negative_prompt
        if profile.key == "sdxl" and self._pipeline_supports("prompt_2"):
            args["prompt_2"] = plan.prompt
        if (
            profile.key == "sdxl"
            and plan.negative_prompt
            and self._pipeline_supports("negative_prompt_2")
        ):
            args["negative_prompt_2"] = plan.negative_prompt
        return args

    def generate(
        self,
        request: GenerateImageRequest,
        plan: ImagePromptPlan,
        regenerated_from: str | None = None,
    ) -> ImageRecord:
        profile = self.resolve_profile(request.model_profile)
        self._load_pipeline(profile)
        width, height, steps, guidance, seed = self._generation_values(profile, request, plan)
        generation_id = uuid.uuid4().hex
        filename = f"{generation_id}.png"
        output_path: Path = self.settings.generated_dir / filename
        output_path.parent.mkdir(parents=True, exist_ok=True)

        args = self._pipeline_args(
            profile,
            plan,
            width=width,
            height=height,
            steps=steps,
            guidance=guidance,
            seed=seed,
        )

        print("[ImageModel] --------------------------------------------------")
        print("[ImageModel] request:", request.prompt)
        print("[ImageModel] effective:", plan.prompt)
        print("[ImageModel] type/ratio:", plan.visual_type, plan.aspect_ratio)
        print("[ImageModel] profile:", profile.key)
        print("[ImageModel] size/steps/guidance/seed:", width, height, steps, guidance, seed)

        try:
            inference_started = time.perf_counter()
            with self._generation_lock, torch.inference_mode():
                result = self.pipeline(**args)
                if not getattr(result, "images", None):
                    raise RuntimeError("Image pipeline returned no images")
                image = result.images[0]
                image.save(output_path, format="PNG", optimize=True)
            inference_seconds = time.perf_counter() - inference_started
            print(f"[Timing] image inference: {inference_seconds:.2f}s")
            print(f"[Timing] average per step: {inference_seconds / max(steps, 1):.2f}s")
        finally:
            self._clear_device_cache()

        return ImageRecord(
            id=generation_id,
            prompt=request.prompt.strip(),
            effective_prompt=plan.prompt,
            negative_prompt=plan.negative_prompt,
            visual_type=plan.visual_type,
            aspect_ratio=plan.aspect_ratio,
            planner_used=plan.planner_used,
            model_profile=profile.key,
            model_id=profile.model_id,
            width=width,
            height=height,
            steps=steps,
            guidance_scale=guidance,
            seed=seed,
            filename=filename,
            image_url=f"/generated/{filename}",
            created_at=datetime.now(timezone.utc),
            device=self.device,
            regenerated_from=regenerated_from,
        )

    def _clear_device_cache(self) -> None:
        gc.collect()
        if self.device == "cuda":
            torch.cuda.empty_cache()
        elif self.device == "mps" and hasattr(torch, "mps"):
            torch.mps.empty_cache()
