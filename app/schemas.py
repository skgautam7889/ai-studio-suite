from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field, model_validator


ChatRole = Literal["system", "user", "assistant"]
ResearchProvider = Literal["web", "google", "github", "stackoverflow", "blogs"]
AspectRatio = Literal["1:1", "16:9", "9:16", "4:3", "3:4", "3:2", "2:3", "4:1", "3:1"]
VisualType = Literal[
    "general",
    "photo",
    "portrait",
    "product",
    "architecture",
    "logo",
    "icon",
    "banner",
    "poster",
    "thumbnail",
    "illustration",
    "artwork",
    "3d",
    "infographic",
    "ui",
]


class ChatMessage(BaseModel):
    role: ChatRole
    content: str
    images: list[str] = Field(default_factory=list)


class ResearchOptions(BaseModel):
    enabled: bool = False
    providers: list[ResearchProvider] = Field(
        default_factory=lambda: ["web", "github", "stackoverflow", "blogs"]
    )
    max_results: int = Field(default=8, ge=1, le=20)
    fetch_pages: bool = True


class ResearchResult(BaseModel):
    source: str
    title: str
    url: str
    snippet: str = ""
    content: str = ""
    score: float | None = None
    metadata: dict[str, str | int | float | bool | None] = Field(default_factory=dict)


class ResearchResponse(BaseModel):
    query: str
    results: list[ResearchResult]
    providers_used: list[str]
    errors: list[str] = Field(default_factory=list)


class ResearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=10000)
    options: ResearchOptions = Field(default_factory=lambda: ResearchOptions(enabled=True))


class AttachmentRecord(BaseModel):
    id: str
    message_id: str | None = None
    original_name: str
    stored_name: str
    mime_type: str
    size_bytes: int
    url: str
    created_at: datetime


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=30000)
    model: str | None = None
    conversation_id: str | None = None
    system_prompt: str | None = Field(default=None, max_length=20000)
    history: list[ChatMessage] = Field(default_factory=list)
    # Backward compatible transport field. Prefer attachment_ids in the UI/API.
    image_base64: str | None = None
    image_base64s: list[str] = Field(default_factory=list)
    attachment_ids: list[str] = Field(default_factory=list, max_length=4)
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    keep_alive: str | int | None = None
    research: ResearchOptions = Field(default_factory=ResearchOptions)


class ChatResponse(BaseModel):
    conversation_id: str
    model: str
    content: str
    created_at: str = ""
    done: bool = True
    sources: list[ResearchResult] = Field(default_factory=list)


class ModelItem(BaseModel):
    name: str
    size: int | None = None
    modified_at: str | None = None
    capabilities: list[str] = Field(default_factory=list)


class ModelsResponse(BaseModel):
    models: list[ModelItem] = Field(default_factory=list)


class ConversationCreate(BaseModel):
    title: str | None = Field(default=None, max_length=180)
    model: str | None = None
    system_prompt: str | None = Field(default=None, max_length=20000)


class ConversationUpdate(BaseModel):
    title: str | None = Field(default=None, min_length=1, max_length=180)
    model: str | None = None
    system_prompt: str | None = Field(default=None, max_length=20000)


class ConversationSummary(BaseModel):
    id: str
    title: str
    model: str | None = None
    created_at: datetime
    updated_at: datetime
    message_count: int = 0


class StoredMessage(BaseModel):
    id: str
    conversation_id: str
    role: ChatRole
    content: str
    sources: list[ResearchResult] = Field(default_factory=list)
    attachments: list[AttachmentRecord] = Field(default_factory=list)
    created_at: datetime


class ConversationDetail(ConversationSummary):
    system_prompt: str | None = None
    messages: list[StoredMessage] = Field(default_factory=list)


class ImageModelProfile(BaseModel):
    key: str
    label: str
    model_id: str
    description: str
    recommended_for: str
    default_steps: int
    default_guidance: float
    gated: bool = False
    heavy: bool = False


class ImageModelsResponse(BaseModel):
    default_profile: str
    active_profile: str | None = None
    loaded: bool = False
    profiles: list[ImageModelProfile]


class GenerateImageRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=6000)
    negative_prompt: str | None = Field(default=None, max_length=4000)
    model_profile: str | None = None
    width: int | None = Field(default=None, ge=256, le=4096)
    height: int | None = Field(default=None, ge=256, le=4096)
    aspect_ratio: AspectRatio | None = None
    steps: int | None = Field(default=None, ge=1, le=100)
    guidance_scale: float | None = Field(default=None, ge=0.0, le=20.0)
    seed: int | None = Field(default=None, ge=0, le=2_147_483_647)
    enhance_prompt: bool = True

    @model_validator(mode="after")
    def validate_dimensions(self):
        if (self.width is None) != (self.height is None):
            raise ValueError("width and height must both be provided or both be omitted")
        return self


class RegenerateImageRequest(BaseModel):
    prompt: str | None = Field(default=None, min_length=1, max_length=6000)
    negative_prompt: str | None = Field(default=None, max_length=4000)
    model_profile: str | None = None
    width: int | None = Field(default=None, ge=256, le=4096)
    height: int | None = Field(default=None, ge=256, le=4096)
    aspect_ratio: AspectRatio | None = None
    steps: int | None = Field(default=None, ge=1, le=100)
    guidance_scale: float | None = Field(default=None, ge=0.0, le=20.0)
    seed: int | None = Field(default=None, ge=0, le=2_147_483_647)
    enhance_prompt: bool | None = None

    @model_validator(mode="after")
    def validate_dimensions(self):
        if (self.width is None) != (self.height is None):
            raise ValueError("width and height must both be provided or both be omitted")
        return self


class ImagePromptPlan(BaseModel):
    original_prompt: str
    prompt: str
    negative_prompt: str | None = None
    visual_type: VisualType = "general"
    aspect_ratio: AspectRatio = "1:1"
    planner_used: bool = False


class ImageRecord(BaseModel):
    id: str
    prompt: str
    effective_prompt: str
    negative_prompt: str | None = None
    visual_type: VisualType = "general"
    aspect_ratio: AspectRatio = "1:1"
    planner_used: bool = False
    model_profile: str
    model_id: str
    width: int
    height: int
    steps: int
    guidance_scale: float
    seed: int
    filename: str
    image_url: str
    created_at: datetime
    device: str
    regenerated_from: str | None = None


class HealthResponse(BaseModel):
    status: str
    app_name: str
    version: str
    image_device: str
    image_model_loaded: bool
    active_image_profile: str | None = None
    ollama_base_url: str
    ollama_available: bool
    default_chat_model: str
    default_vision_model: str
    research_enabled: bool
    google_search_available: bool
    max_upload_mb: int
