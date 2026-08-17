from app.prompt_service import ImagePromptService
from app.schemas import GenerateImageRequest


def build_service():
    # _fallback_plan has no dependency on settings/Ollama state.
    return ImagePromptService.__new__(ImagePromptService)


def test_youtube_thumbnail_ratio():
    service = build_service()
    request = GenerateImageRequest(prompt="Create a YouTube thumbnail for Laravel APIs")
    plan = service._fallback(request)
    assert plan.visual_type == "thumbnail"
    assert plan.aspect_ratio == "16:9"
    assert "Laravel" in plan.prompt


def test_logo_stays_logo():
    service = build_service()
    request = GenerateImageRequest(prompt="Minimal logo for Artisan Lab")
    plan = service._fallback(request)
    assert plan.visual_type == "logo"
    assert plan.aspect_ratio == "1:1"
    assert "Artisan Lab" in plan.prompt
