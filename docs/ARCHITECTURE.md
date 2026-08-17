# Architecture

```text
Browser UI
  ├── Conversation sidebar
  ├── Chat composer + image attachment
  ├── Research controls
  └── Image Studio
       |
       v
FastAPI
  ├── Conversation + upload APIs
  ├── SSE chat API
  ├── Research service
  ├── Ollama service
  ├── Image prompt planner
  └── Diffusers image service
       |
       ├── SQLite: data/studio.db
       ├── Chat images: uploads/chat/
       └── Generated images: generated/
```

## Separation of concerns

Conversation images are for analysis/vision. Image Studio is for generation. The two flows are intentionally separate.

## Persistence

SQLite uses WAL mode and foreign keys. Deleting a conversation deletes its message and attachment rows, and the API also removes the stored attachment files.
