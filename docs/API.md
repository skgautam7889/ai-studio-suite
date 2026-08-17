# API Reference

Swagger is generated automatically at `/docs`.

## Conversations

- `GET /api/v1/conversations`
- `POST /api/v1/conversations`
- `GET /api/v1/conversations/{id}`
- `PATCH /api/v1/conversations/{id}`
- `DELETE /api/v1/conversations/{id}`

## Upload a chat image

Multipart form request:

```http
POST /api/v1/uploads/chat-image
Content-Type: multipart/form-data
file=<image>
```

The response contains an attachment `id`. Send that ID with the chat request:

```json
{
  "model": "qwen3.5:4b",
  "message": "Explain this screenshot",
  "attachment_ids": ["ATTACHMENT_ID"]
}
```

## Chat

- `POST /api/v1/chat/complete`
- `POST /api/v1/chat/stream` (SSE)

Streaming events:

- `meta` — conversation/model/source/attachment metadata
- `token` — incremental assistant text
- `done` — completed content
- `error` — request failure

## Research

- `POST /api/v1/research/search`

## Image Studio

- `GET /api/v1/images/models`
- `POST /api/v1/images/models/unload`
- `POST /api/v1/images/plan`
- `GET /api/v1/images`
- `GET /api/v1/images/{id}`
- `POST /api/v1/images/generate`
- `POST /api/v1/images/{id}/regenerate`
- `DELETE /api/v1/images/{id}`
