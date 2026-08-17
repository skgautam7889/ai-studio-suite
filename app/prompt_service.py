from __future__ import annotations

import json
import re
from typing import Any

from app.config import Settings
from app.ollama_service import OllamaService
from app.schemas import GenerateImageRequest, ImagePromptPlan


class ImagePromptService:
    """Turns a free-form user image request into a faithful generation plan."""

    VALID_TYPES = {
        "general", "photo", "portrait", "product", "architecture", "logo", "icon",
        "banner", "poster", "thumbnail", "illustration", "artwork", "3d", "infographic", "ui",
    }
    VALID_RATIOS = {"1:1", "16:9", "9:16", "4:3", "3:4", "3:2", "2:3", "4:1", "3:1"}

    SYSTEM_PROMPT = """
You are the image-art director for a general-purpose image generator.
Return ONLY one JSON object with: prompt, negative_prompt, visual_type, aspect_ratio.

The user request is the source of truth. Never replace the main subject. Never add a cat, dog,
person, car, building, brand, logo, or other central object unless the request requires it.
Do not force photorealism: preserve explicit styles such as logo, vector, cartoon, anime,
watercolor, realistic photography, 3D, UI mockup, poster, infographic, product render, etc.
Preserve exact quoted text exactly. For brand/logo requests, do not invent extra wording.
For social assets, design the composition for the platform and keep important content in safe areas.
For a plain object/person/building request, produce one coherent scene unless the user asks for a collage.
Add useful art-direction details only when they do not change the requested subject or intent.

visual_type must be one of:
general, photo, portrait, product, architecture, logo, icon, banner, poster, thumbnail,
illustration, artwork, 3d, infographic, ui.

aspect_ratio must be one of:
1:1, 16:9, 9:16, 4:3, 3:4, 3:2, 2:3, 4:1, 3:1.

Useful defaults:
logo/icon 1:1; YouTube thumbnail 16:9; YouTube banner 16:9; LinkedIn banner 4:1;
Facebook cover 3:1; portrait 3:4; phone/story 9:16; poster 3:4; landscape 16:9;
square social post 1:1. If the user specifies dimensions/aspect ratio, follow them.
""".strip()

    def __init__(self, settings: Settings, ollama: OllamaService) -> None:
        self.settings = settings
        self.ollama = ollama

    async def plan(self, request: GenerateImageRequest) -> ImagePromptPlan:
        fallback = self._fallback(request)
        if not request.enhance_prompt:
            return fallback
        try:
            planner_model = self.settings.prompt_planner_model or self.settings.default_chat_model
            from app.schemas import ChatRequest

            planner_request = ChatRequest(
                model=planner_model,
                message=json.dumps(
                    {
                        "user_prompt": request.prompt,
                        "user_negative_prompt": request.negative_prompt,
                        "requested_aspect_ratio": request.aspect_ratio,
                        "requested_width": request.width,
                        "requested_height": request.height,
                    },
                    ensure_ascii=False,
                ),
                system_prompt=self.SYSTEM_PROMPT,
                temperature=0.1,
            )
            result = await self.ollama.complete(planner_request)
            content = result.get("message", {}).get("content", "")
            payload = self._parse_json(content)
            planned_prompt = str(payload.get("prompt") or request.prompt).strip()
            final_prompt = self._combine_original_and_planned(request.prompt.strip(), planned_prompt)

            visual_type = str(payload.get("visual_type") or fallback.visual_type).lower().strip()
            if visual_type not in self.VALID_TYPES:
                visual_type = fallback.visual_type

            ratio = str(payload.get("aspect_ratio") or fallback.aspect_ratio).strip()
            if ratio not in self.VALID_RATIOS:
                ratio = fallback.aspect_ratio
            if request.aspect_ratio:
                ratio = request.aspect_ratio

            negative = self._merge_negative(
                str(payload.get("negative_prompt") or "").strip() or None,
                request.negative_prompt,
            )
            return ImagePromptPlan(
                original_prompt=request.prompt.strip(),
                prompt=final_prompt,
                negative_prompt=negative,
                visual_type=visual_type,
                aspect_ratio=ratio,
                planner_used=True,
            )
        except Exception as error:
            print("[PromptPlanner] Fallback used:", error)
            return fallback

    def _fallback(self, request: GenerateImageRequest) -> ImagePromptPlan:
        prompt = request.prompt.strip()
        lower = prompt.lower()
        visual_type = "general"
        ratio = request.aspect_ratio or "1:1"

        rules = [
            (("youtube thumbnail", "video thumbnail"), "thumbnail", "16:9"),
            (("linkedin banner", "linkedin cover"), "banner", "4:1"),
            (("youtube banner", "channel art", "channel banner"), "banner", "16:9"),
            (("facebook cover", "facebook banner", "fb cover", "fb banner"), "banner", "3:1"),
            (("instagram story", "story image", "phone wallpaper"), "banner", "9:16"),
            (("logo",), "logo", "1:1"),
            (("icon",), "icon", "1:1"),
            (("infographic",), "infographic", "3:4"),
            (("poster",), "poster", "3:4"),
            (("banner", "cover image"), "banner", "3:1"),
            (("ui mockup", "dashboard ui", "website ui", "app ui"), "ui", "16:9"),
            (("illustration", "illustrated"), "illustration", ratio),
            (("painting", "watercolor", "artwork"), "artwork", ratio),
            (("3d render", "3d image", "3d model"), "3d", ratio),
            (("portrait", "headshot"), "portrait", "3:4"),
            (("photorealistic", "realistic photo", "photograph", "photo of"), "photo", ratio),
            (("building", "architecture", "house", "interior design"), "architecture", ratio),
            (("product shot", "product image", "smartphone", "laptop", "device", "watch", "headphones"), "product", ratio),
        ]
        for needles, kind, suggested_ratio in rules:
            if any(needle in lower for needle in needles):
                visual_type = kind
                if not request.aspect_ratio:
                    ratio = suggested_ratio
                break

        return ImagePromptPlan(
            original_prompt=prompt,
            prompt=prompt,
            negative_prompt=request.negative_prompt,
            visual_type=visual_type,
            aspect_ratio=ratio,
            planner_used=False,
        )

    @staticmethod
    def _combine_original_and_planned(original: str, planned: str) -> str:
        if not planned or planned.lower() == original.lower():
            return original
        if original.lower() in planned.lower():
            return planned
        # Original comes first so the main subject cannot be buried by the enhancement.
        return f"{original}. Art direction: {planned}"

    @staticmethod
    def _merge_negative(first: str | None, second: str | None) -> str | None:
        values: list[str] = []
        for value in (first, second):
            if value and value.strip() and value.strip() not in values:
                values.append(value.strip())
        return ", ".join(values) if values else None

    @staticmethod
    def _parse_json(content: str) -> dict[str, Any]:
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", content.strip(), flags=re.I | re.S)
        try:
            payload = json.loads(cleaned)
        except json.JSONDecodeError:
            start, end = cleaned.find("{"), cleaned.rfind("}")
            if start < 0 or end <= start:
                raise
            payload = json.loads(cleaned[start : end + 1])
        if not isinstance(payload, dict):
            raise ValueError("Prompt planner did not return a JSON object")
        return payload
