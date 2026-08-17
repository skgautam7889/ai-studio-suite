from __future__ import annotations

import base64
import json
import uuid
from io import BytesIO
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, Query, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError
from starlette.concurrency import run_in_threadpool

from app.config import get_settings
from app.database import Database
from app.image_service import ImageModelService
from app.ollama_service import OllamaService, OllamaUnavailableError
from app.prompt_service import ImagePromptService
from app.research_service import ResearchService
from app.schemas import (
    AttachmentRecord,
    ChatMessage,
    ChatRequest,
    ChatResponse,
    ConversationCreate,
    ConversationDetail,
    ConversationSummary,
    ConversationUpdate,
    GenerateImageRequest,
    HealthResponse,
    ImageModelsResponse,
    ImagePromptPlan,
    ImageRecord,
    ModelsResponse,
    RegenerateImageRequest,
    ResearchRequest,
    ResearchResponse,
)


settings = get_settings()
database = Database(settings.database_path)
ollama_service = OllamaService(settings)
research_service = ResearchService(settings)
prompt_service = ImagePromptService(settings, ollama_service)
image_service = ImageModelService(settings)

app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    description=(
        "Local AI workspace with persistent ChatGPT-style conversations, Ollama streaming chat, "
        "vision attachments, optional research grounding, and local multi-profile image generation."
    ),
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.origins,
    allow_credentials=settings.origins != ["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/assets", StaticFiles(directory=settings.web_dir), name="assets")
app.mount("/generated", StaticFiles(directory=settings.generated_dir), name="generated")
app.mount("/uploads", StaticFiles(directory=settings.uploads_dir), name="uploads")


@app.get("/", include_in_schema=False)
def home() -> FileResponse:
    return FileResponse(settings.web_dir / "index.html")


@app.get("/api/v1/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    return HealthResponse(
        status="ok",
        app_name=settings.app_name,
        version=settings.app_version,
        image_device=image_service.device,
        image_model_loaded=image_service.is_loaded,
        active_image_profile=image_service.active_profile,
        ollama_base_url=settings.ollama_base_url,
        ollama_available=await ollama_service.is_available(),
        default_chat_model=settings.default_chat_model,
        default_vision_model=settings.default_vision_model,
        research_enabled=settings.research_enabled,
        google_search_available=settings.google_search_available,
        max_upload_mb=settings.max_upload_mb,
    )


# ---------------------------------------------------------------------------
# Conversations
# ---------------------------------------------------------------------------

@app.get("/api/v1/conversations", response_model=list[ConversationSummary])
def list_conversations(
    limit: int = Query(default=100, ge=1, le=500),
) -> list[ConversationSummary]:
    return database.list_conversations(limit=limit)


@app.post(
    "/api/v1/conversations",
    response_model=ConversationSummary,
    status_code=status.HTTP_201_CREATED,
)
def create_conversation(request: ConversationCreate) -> ConversationSummary:
    title = (request.title or "New conversation").strip() or "New conversation"
    return database.create_conversation(
        title=title[:180],
        model=request.model,
        system_prompt=request.system_prompt,
    )


@app.get("/api/v1/conversations/{conversation_id}", response_model=ConversationDetail)
def get_conversation(conversation_id: str) -> ConversationDetail:
    conversation = database.get_conversation(conversation_id)
    if conversation is None:
        raise HTTPException(status_code=404, detail="Conversation not found")
    return conversation


@app.patch("/api/v1/conversations/{conversation_id}", response_model=ConversationSummary)
def update_conversation(
    conversation_id: str,
    request: ConversationUpdate,
) -> ConversationSummary:
    title = request.title.strip() if request.title is not None else None
    updated = database.update_conversation(
        conversation_id,
        title=title,
        model=request.model,
        system_prompt=request.system_prompt,
    )
    if updated is None:
        raise HTTPException(status_code=404, detail="Conversation not found")
    return updated


@app.delete("/api/v1/conversations/{conversation_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_conversation(conversation_id: str) -> None:
    deleted, stored_names = database.delete_conversation(conversation_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Conversation not found")
    upload_dir = settings.uploads_dir / "chat"
    for stored_name in stored_names:
        (upload_dir / stored_name).unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# Chat image uploads
# ---------------------------------------------------------------------------

@app.post(
    "/api/v1/uploads/chat-image",
    response_model=AttachmentRecord,
    status_code=status.HTTP_201_CREATED,
)
async def upload_chat_image(file: UploadFile = File(...)) -> AttachmentRecord:
    max_bytes = settings.max_upload_mb * 1024 * 1024
    raw = await file.read(max_bytes + 1)
    if len(raw) > max_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"Image is too large. Maximum upload size is {settings.max_upload_mb} MB.",
        )
    if not raw:
        raise HTTPException(status_code=400, detail="Uploaded image is empty.")

    try:
        image = Image.open(BytesIO(raw))
        image.load()
    except (UnidentifiedImageError, OSError) as error:
        raise HTTPException(status_code=400, detail="The uploaded file is not a valid image.") from error

    # Normalize chat attachments to PNG so Ollama receives a predictable image format.
    if image.mode not in {"RGB", "RGBA"}:
        image = image.convert("RGB")
    max_dimension = settings.max_vision_dimension
    if max(image.size) > max_dimension:
        image.thumbnail((max_dimension, max_dimension), Image.Resampling.LANCZOS)

    buffer = BytesIO()
    image.save(buffer, format="PNG", optimize=True)
    normalized = buffer.getvalue()

    stored_name = f"{uuid.uuid4().hex}.png"
    chat_upload_dir = settings.uploads_dir / "chat"
    chat_upload_dir.mkdir(parents=True, exist_ok=True)
    output_path = chat_upload_dir / stored_name
    output_path.write_bytes(normalized)

    original_name = Path(file.filename or "image.png").name[:255]
    return database.create_attachment(
        original_name=original_name,
        stored_name=stored_name,
        mime_type="image/png",
        size_bytes=len(normalized),
        url=f"/uploads/chat/{stored_name}",
    )


# ---------------------------------------------------------------------------
# Chat / Ollama
# ---------------------------------------------------------------------------

@app.get("/api/v1/chat/models", response_model=ModelsResponse)
async def list_chat_models() -> ModelsResponse:
    try:
        return ModelsResponse(models=await ollama_service.list_models())
    except OllamaUnavailableError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error


def _title_from_message(message: str) -> str:
    cleaned = " ".join(message.split())
    return (cleaned[:72] + "…") if len(cleaned) > 72 else (cleaned or "New conversation")


def _attachment_to_base64(attachment: AttachmentRecord) -> str | None:
    path = settings.uploads_dir / "chat" / attachment.stored_name
    if not path.exists() or not path.is_file():
        return None
    return base64.b64encode(path.read_bytes()).decode("ascii")


def _resolve_current_images(request: ChatRequest) -> tuple[list[str], list[AttachmentRecord]]:
    attachments = database.get_attachments(request.attachment_ids)
    requested_ids = list(dict.fromkeys(request.attachment_ids))[:4]
    found_ids = {item.id for item in attachments}
    missing = [item for item in requested_ids if item not in found_ids]
    if missing:
        raise HTTPException(status_code=400, detail="One or more chat attachments were not found.")
    if any(item.message_id is not None for item in attachments):
        raise HTTPException(status_code=400, detail="A chat attachment has already been sent.")

    images = list(request.image_base64s)
    if request.image_base64:
        images.append(request.image_base64)
    for attachment in attachments:
        encoded = _attachment_to_base64(attachment)
        if encoded:
            images.append(encoded)
    return images[:4], attachments


def _history_from_conversation(conversation: ConversationDetail) -> list[ChatMessage]:
    recent = conversation.messages[-30:]
    # Include image bytes only for recent messages, capped to four images total.
    image_budget = 4
    attachment_window = {item.id for item in recent[-8:]}
    history: list[ChatMessage] = []
    for item in recent:
        if item.role not in {"user", "assistant"}:
            continue
        images: list[str] = []
        if item.id in attachment_window and image_budget > 0:
            for attachment in item.attachments:
                if image_budget <= 0:
                    break
                encoded = _attachment_to_base64(attachment)
                if encoded:
                    images.append(encoded)
                    image_budget -= 1
        history.append(ChatMessage(role=item.role, content=item.content, images=images))
    return history


def _prepare_conversation(request: ChatRequest) -> tuple[str, list[ChatMessage], str | None]:
    if request.conversation_id:
        existing = database.get_conversation(request.conversation_id)
        if existing is None:
            raise HTTPException(status_code=404, detail="Conversation not found")
        history = _history_from_conversation(existing)
        system_prompt = request.system_prompt if request.system_prompt is not None else existing.system_prompt
        database.update_conversation_settings(
            existing.id,
            model=request.model,
            system_prompt=system_prompt,
        )
        return existing.id, history, system_prompt

    created = database.create_conversation(
        title=_title_from_message(request.message),
        model=request.model,
        system_prompt=request.system_prompt,
    )
    return created.id, request.history[-30:], request.system_prompt


@app.post("/api/v1/research/search", response_model=ResearchResponse)
async def research_preview(request: ResearchRequest) -> ResearchResponse:
    options = request.options.model_copy(update={"enabled": True})
    return await research_service.search(request.query, options)


@app.post("/api/v1/chat/complete", response_model=ChatResponse)
async def complete_chat(request: ChatRequest) -> ChatResponse:
    current_images, attachments = _resolve_current_images(request)
    conversation_id, history, system_prompt = _prepare_conversation(request)
    working_request = request.model_copy(
        update={
            "conversation_id": conversation_id,
            "history": history,
            "system_prompt": system_prompt,
            "image_base64": None,
            "image_base64s": current_images,
        }
    )

    research = await research_service.search(request.message, request.research)
    context = research_service.format_context(research)
    database.add_message(
        conversation_id,
        role="user",
        content=request.message,
        attachment_ids=[item.id for item in attachments],
    )

    try:
        result = await ollama_service.complete(working_request, context)
        content = result.get("message", {}).get("content", "")
        database.add_message(
            conversation_id,
            role="assistant",
            content=content,
            sources=research.results,
        )
        return ChatResponse(
            conversation_id=conversation_id,
            model=result.get("model", request.model or settings.default_chat_model),
            content=content,
            created_at=result.get("created_at", ""),
            done=result.get("done", True),
            sources=research.results,
        )
    except OllamaUnavailableError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error


def _sse(event: str, payload: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"


@app.post("/api/v1/chat/stream")
async def stream_chat(request: ChatRequest) -> StreamingResponse:
    current_images, attachments = _resolve_current_images(request)
    conversation_id, history, system_prompt = _prepare_conversation(request)
    working_request = request.model_copy(
        update={
            "conversation_id": conversation_id,
            "history": history,
            "system_prompt": system_prompt,
            "image_base64": None,
            "image_base64s": current_images,
        }
    )

    async def generator():
        final_text = ""
        try:
            research = await research_service.search(request.message, request.research)
            context = research_service.format_context(research)
            stored_user = database.add_message(
                conversation_id,
                role="user",
                content=request.message,
                attachment_ids=[item.id for item in attachments],
            )

            yield _sse(
                "meta",
                {
                    "conversation_id": conversation_id,
                    "model": request.model or settings.default_chat_model,
                    "attachments": [item.model_dump(mode="json") for item in stored_user.attachments],
                    "sources": [item.model_dump(mode="json") for item in research.results],
                    "research_errors": research.errors,
                },
            )

            async for chunk in ollama_service.stream(working_request, context):
                final_text += chunk
                yield _sse("token", {"content": chunk})

            database.add_message(
                conversation_id,
                role="assistant",
                content=final_text,
                sources=research.results,
            )
            yield _sse("done", {"conversation_id": conversation_id, "content": final_text})
        except OllamaUnavailableError as error:
            yield _sse("error", {"message": str(error)})
        except Exception as error:
            yield _sse("error", {"message": f"Chat failed: {error}"})

    return StreamingResponse(
        generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
            "Connection": "keep-alive",
        },
    )


# ---------------------------------------------------------------------------
# Image models / prompt planning
# ---------------------------------------------------------------------------

@app.get("/api/v1/images/models", response_model=ImageModelsResponse)
def list_image_models() -> ImageModelsResponse:
    return ImageModelsResponse(
        default_profile=settings.default_image_profile,
        active_profile=image_service.active_profile,
        loaded=image_service.is_loaded,
        profiles=image_service.list_profiles(),
    )


@app.post("/api/v1/images/models/unload", status_code=status.HTTP_204_NO_CONTENT)
def unload_image_model() -> None:
    image_service.unload()


@app.post("/api/v1/images/plan", response_model=ImagePromptPlan)
async def preview_image_plan(request: GenerateImageRequest) -> ImagePromptPlan:
    return await prompt_service.plan(request)


@app.get("/api/v1/images", response_model=list[ImageRecord])
def list_images(
    limit: int = Query(default=40, ge=1, le=200),
) -> list[ImageRecord]:
    return database.list_images(limit=limit)


@app.get("/api/v1/images/{generation_id}", response_model=ImageRecord)
def get_image(generation_id: str) -> ImageRecord:
    record = database.get_image(generation_id)
    if record is None:
        raise HTTPException(status_code=404, detail="Generation not found")
    return record


@app.post(
    "/api/v1/images/generate",
    response_model=ImageRecord,
    status_code=status.HTTP_201_CREATED,
)
async def generate_image(request: GenerateImageRequest) -> ImageRecord:
    try:
        plan = await prompt_service.plan(request)
        record = await run_in_threadpool(image_service.generate, request, plan, None)
        return database.add_image(record)
    except Exception as error:
        print("[ImageGeneration] Error:", error)
        raise HTTPException(status_code=500, detail=f"Image generation failed: {error}") from error


@app.post(
    "/api/v1/images/{generation_id}/regenerate",
    response_model=ImageRecord,
    status_code=status.HTTP_201_CREATED,
)
async def regenerate_image(
    generation_id: str,
    overrides: RegenerateImageRequest | None = None,
) -> ImageRecord:
    source = database.get_image(generation_id)
    if source is None:
        raise HTTPException(status_code=404, detail="Source generation not found")

    overrides = overrides or RegenerateImageRequest()
    request = GenerateImageRequest(
        prompt=overrides.prompt if overrides.prompt is not None else source.prompt,
        negative_prompt=(
            overrides.negative_prompt if overrides.negative_prompt is not None else source.negative_prompt
        ),
        model_profile=(
            overrides.model_profile if overrides.model_profile is not None else source.model_profile
        ),
        width=overrides.width if overrides.width is not None else source.width,
        height=overrides.height if overrides.height is not None else source.height,
        aspect_ratio=(overrides.aspect_ratio if overrides.aspect_ratio is not None else source.aspect_ratio),
        steps=overrides.steps if overrides.steps is not None else source.steps,
        guidance_scale=(
            overrides.guidance_scale if overrides.guidance_scale is not None else source.guidance_scale
        ),
        seed=overrides.seed,
        enhance_prompt=overrides.enhance_prompt if overrides.enhance_prompt is not None else True,
    )

    try:
        plan = await prompt_service.plan(request)
        record = await run_in_threadpool(image_service.generate, request, plan, source.id)
        return database.add_image(record)
    except Exception as error:
        print("[ImageRegeneration] Error:", error)
        raise HTTPException(status_code=500, detail=f"Image regeneration failed: {error}") from error


@app.delete("/api/v1/images/{generation_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_image(generation_id: str) -> None:
    record = database.delete_image(generation_id)
    if record is None:
        raise HTTPException(status_code=404, detail="Generation not found")

    image_path: Path = settings.generated_dir / record.filename
    image_path.unlink(missing_ok=True)
