# Chat & Conversations

## Purpose

The chat module is the primary workspace. It is designed for persistent multi-turn conversations rather than one-off completions.

## Stored data

SQLite stores:

- conversations
- user/assistant messages
- research sources attached to assistant messages
- image attachment metadata attached to user messages

Image bytes are stored in `uploads/chat/`; generated images are stored separately in `generated/`.

## Vision attachments

`POST /api/v1/uploads/chat-image` accepts an image, validates it with Pillow, limits its size, normalizes it to PNG and returns an attachment ID. The chat request sends `attachment_ids`, not large Base64 strings from the browser. The backend loads the stored file and converts it to Base64 only when sending it to Ollama.

Recent previous message attachments are also added to Ollama history, allowing follow-up prompts such as “compare this with the previous screenshot.”

## Rich response renderer

The browser renders a safe local Markdown subset after HTML escaping:

- headings
- paragraphs
- strong/emphasis
- links
- unordered/ordered lists
- blockquotes
- horizontal rules
- tables
- inline code
- fenced code blocks
- copy-code actions

No remote Markdown/JavaScript CDN is required.

## Research

Research is optional per request. Search results are not silently mixed into normal local chat unless the toggle is enabled.
