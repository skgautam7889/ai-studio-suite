from __future__ import annotations

import json
from typing import Any, AsyncIterator

import httpx

from app.config import Settings
from app.schemas import ChatRequest, ModelItem


class OllamaUnavailableError(RuntimeError):
    pass


class OllamaService:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def _client(self) -> httpx.AsyncClient:
        return httpx.AsyncClient(
            base_url=self.settings.ollama_base_url,
            timeout=self.settings.ollama_timeout_seconds,
        )

    async def is_available(self) -> bool:
        try:
            async with self._client() as client:
                response = await client.get("/api/tags")
                response.raise_for_status()
                return True
        except Exception:
            return False

    async def list_models(self) -> list[ModelItem]:
        try:
            async with self._client() as client:
                response = await client.get("/api/tags")
                response.raise_for_status()
                payload = response.json()
        except Exception as error:
            raise OllamaUnavailableError(
                "Ollama is unavailable. Start it with 'ollama serve' and pull at least one model."
            ) from error

        models: list[ModelItem] = []
        for item in payload.get("models", []):
            name = item.get("name", "")
            capabilities: list[str] = []
            try:
                details = await self.show_model(name)
                capabilities = list(details.get("capabilities") or [])
            except Exception:
                pass
            models.append(
                ModelItem(
                    name=name,
                    size=item.get("size"),
                    modified_at=item.get("modified_at"),
                    capabilities=capabilities,
                )
            )
        return models

    async def show_model(self, model: str) -> dict[str, Any]:
        async with self._client() as client:
            response = await client.post("/api/show", json={"model": model})
            response.raise_for_status()
            return response.json()

    def _build_messages(
        self,
        request: ChatRequest,
        research_context: str = "",
    ) -> list[dict[str, Any]]:
        messages: list[dict[str, Any]] = []

        system_parts = []
        if request.system_prompt:
            system_parts.append(request.system_prompt.strip())
        if research_context:
            system_parts.append(research_context.strip())

        if system_parts:
            messages.append({"role": "system", "content": "\n\n".join(system_parts)})

        for message in request.history:
            if message.role == "system":
                # The explicit system prompt above is authoritative.
                continue
            payload = {"role": message.role, "content": message.content}
            if message.images:
                payload["images"] = message.images
            messages.append(payload)

        user_message: dict[str, Any] = {
            "role": "user",
            "content": request.message,
        }
        images = list(request.image_base64s)
        if request.image_base64:
            images.append(request.image_base64)
        if images:
            user_message["images"] = images

        messages.append(user_message)
        return messages

    def _build_payload(
        self,
        request: ChatRequest,
        *,
        stream: bool,
        research_context: str = "",
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": request.model or self.settings.default_chat_model,
            "messages": self._build_messages(request, research_context),
            "stream": stream,
            "options": {},
            "keep_alive": request.keep_alive if request.keep_alive is not None else self.settings.keep_alive,
        }
        if request.temperature is not None:
            payload["options"]["temperature"] = request.temperature
        return payload

    async def complete(
        self,
        request: ChatRequest,
        research_context: str = "",
    ) -> dict[str, Any]:
        payload = self._build_payload(request, stream=False, research_context=research_context)
        try:
            async with self._client() as client:
                response = await client.post("/api/chat", json=payload)
                response.raise_for_status()
                return response.json()
        except httpx.ConnectError as error:
            raise OllamaUnavailableError(
                "Cannot connect to Ollama. Make sure 'ollama serve' is running."
            ) from error
        except httpx.TimeoutException as error:
            raise OllamaUnavailableError("Ollama request timed out.") from error
        except httpx.HTTPStatusError as error:
            detail = error.response.text if error.response is not None else str(error)
            raise OllamaUnavailableError(f"Ollama request failed: {detail}") from error
        except Exception as error:
            raise OllamaUnavailableError(
                "Chat request failed. Make sure Ollama is running and the selected model is pulled."
            ) from error

    async def stream(
        self,
        request: ChatRequest,
        research_context: str = "",
    ) -> AsyncIterator[str]:
        payload = self._build_payload(request, stream=True, research_context=research_context)
        try:
            async with self._client() as client:
                async with client.stream("POST", "/api/chat", json=payload) as response:
                    response.raise_for_status()
                    async for line in response.aiter_lines():
                        if not line:
                            continue
                        data = json.loads(line)
                        if not isinstance(data, dict):
                            continue
                        chunk = data.get("message", {}).get("content", "")
                        if chunk:
                            yield chunk
        except httpx.ConnectError as error:
            raise OllamaUnavailableError(
                "Cannot connect to Ollama. Make sure 'ollama serve' is running."
            ) from error
        except httpx.TimeoutException as error:
            raise OllamaUnavailableError("Ollama streaming request timed out.") from error
        except httpx.HTTPStatusError as error:
            detail = error.response.text if error.response is not None else str(error)
            raise OllamaUnavailableError(f"Ollama streaming request failed: {detail}") from error
        except OllamaUnavailableError:
            raise
        except Exception as error:
            raise OllamaUnavailableError(
                "Streaming chat failed. Make sure Ollama is running and the selected model is pulled."
            ) from error
