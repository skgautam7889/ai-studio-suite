# AI Studio Suite Pro 4

A local AI workspace with two clearly separated experiences:

1. **AI Chat** — persistent ChatGPT-style conversations with live Ollama streaming, image/screenshot analysis, rich Markdown/code rendering, conversation history, rename/delete, and optional multi-source research.
2. **Image Studio** — local text-to-image generation with model profiles, prompt planning, history, regenerate, download and delete.

## Included

- FastAPI backend + Swagger/OpenAPI
- SQLite conversation/message/attachment history
- Ollama text + vision chat
- SSE streaming
- Stored image attachments in chat (`uploads/chat/`)
- Previous-image conversation context for recent messages
- Research providers: Web/DDGS, GitHub, Stack Overflow, blogs, optional Google Programmable Search
- Local image generation with Diffusers/PyTorch
- Intel macOS x86_64 compatibility profile (PyTorch 2.2.2 + NumPy 1.x + Diffusers 0.30.3)
- Apple MPS, NVIDIA CUDA and CPU device selection
- Image-generation timing logs
- Professional responsive browser UI
- Postman collection
- Package/system verification script
- Tests and setup documentation

Start with **`RUN_PROJECT.md`**.
