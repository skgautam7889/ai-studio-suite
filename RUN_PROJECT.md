# AI Studio Suite Pro 4 — Run Guide

## 1. Extract

```bash
unzip AI_Studio_Suite_Pro_v4.zip
cd ai-studio-suite-pro-v4
```

## 2. Quick setup (recommended)

On macOS/Linux:

```bash
chmod +x setup.sh
./setup.sh
```

On Windows PowerShell:

```powershell
.\setup.ps1
```

The script creates `.venv`, installs dependencies, creates `.env` when missing, and runs the package/system check.

## 3. Manual Python setup

Use Python 3.11.

```bash
python3.11 --version
python3.11 -m venv .venv
source .venv/bin/activate
```

Windows PowerShell:

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
```

## 4. Install packages

```bash
python -m pip install --upgrade pip setuptools wheel
python -m pip install -r requirements.txt
```

Verify everything:

```bash
python scripts/check_system.py
```

For the Intel Mac setup used during development, the important versions should be:

```text
NumPy       1.26.x
PyTorch     2.2.2
Diffusers   0.30.3
Transformers 4.44.2
Accelerate  0.34.2
MPS         True (when supported by the Mac/GPU)
```

Also run:

```bash
python -m pip check
```

## 5. Environment file

```bash
cp .env.example .env
```

The defaults are suitable for local development. On an Intel macOS x86_64 machine, keep:

```env
DEFAULT_IMAGE_PROFILE=sdxl
FORCE_DEVICE=auto
ENABLE_MODEL_CPU_OFFLOAD=false
MAX_IMAGE_SIZE=1024
MAX_IMAGE_PIXELS=1048576
```

If you have modern NVIDIA/Apple Silicon hardware you can use the other image profiles exposed by the API/UI.

## 6. Ollama

Install and start Ollama, then pull the default model:

```bash
ollama pull qwen3.5:4b
ollama list
```

You may also pull other text/vision-capable models and select them in the UI.

## 7. Start

Development mode:

```bash
chmod +x run.sh
./run.sh
```

Performance/image benchmark mode without Uvicorn auto-reload:

```bash
chmod +x run-fast.sh
./run-fast.sh
```

Windows:

```powershell
.\run.ps1
```

Open:

```text
UI:      http://127.0.0.1:8000
Swagger: http://127.0.0.1:8000/docs
```

## 8. Conversation workflow

- Click **New conversation**.
- Select an Ollama model.
- Send normal messages; responses stream live.
- The first message becomes the conversation title automatically.
- Conversations are stored in `data/studio.db` and survive browser refresh/server restart.
- Hover a conversation to rename or delete it.
- Rich replies support headings, lists, tables, blockquotes, inline code, fenced code blocks and copy-code buttons.

### Image analysis inside chat

Use the **Image** attachment button in the chat composer.

The file is uploaded to:

```text
uploads/chat/
```

and stored against the user message in SQLite. The image is sent to the selected Ollama vision-capable model. It is **not** sent to Image Studio and does **not** create a generated image.

Example prompts:

```text
Describe this screenshot and explain the error.
```

```text
Review this UI and list the important usability problems.
```

```text
Compare this image with the image I sent earlier in this conversation.
```

Recent previous image attachments are included in model history so follow-up image questions can work.

## 9. Research mode

Turn on **Web research** inside the chat toolbar. Sources can include:

- Web search via DDGS
- GitHub repositories/issues/PRs
- Stack Overflow
- Blogs/tutorials
- Optional Google Programmable Search credentials

The backend retrieves source snippets/pages first, injects them as grounding context, and asks Ollama to cite them as `[1]`, `[2]`, etc. Source cards appear under the response.

Optional `.env` values:

```env
GITHUB_TOKEN=
STACKEXCHANGE_KEY=
GOOGLE_SEARCH_API_KEY=
GOOGLE_SEARCH_CX=
```

## 10. Image Studio

Image Studio is separate from conversation image analysis.

It supports:

- arbitrary user prompts
- logo/banner/product/building/person/object/illustration/photo requests
- automatic prompt planning
- aspect ratios
- model profiles
- negative prompt
- steps/guidance/seed
- generation history
- regenerate/download/delete

On Intel macOS x86_64 the UI exposes the compatible SDXL profile only.

The first generation is slower because model files may need to download and load. The terminal prints timing such as:

```text
[Timing] from_pretrained: ...s
[Timing] pipeline.to(mps): ...s
[Timing] image inference: ...s
[Timing] average per step: ...s
```

Use these logs to identify whether the delay is model download/loading or inference.

## 11. Main APIs

```text
GET    /api/v1/health
GET    /api/v1/chat/models
GET    /api/v1/conversations
POST   /api/v1/conversations
GET    /api/v1/conversations/{id}
PATCH  /api/v1/conversations/{id}
DELETE /api/v1/conversations/{id}
POST   /api/v1/uploads/chat-image
POST   /api/v1/chat/complete
POST   /api/v1/chat/stream
POST   /api/v1/research/search
GET    /api/v1/images/models
POST   /api/v1/images/models/unload
POST   /api/v1/images/plan
GET    /api/v1/images
POST   /api/v1/images/generate
POST   /api/v1/images/{id}/regenerate
DELETE /api/v1/images/{id}
```

## 12. Troubleshooting

### Packages

```bash
python scripts/check_system.py
python -m pip check
```

### Ollama

```bash
ollama list
curl http://127.0.0.1:11434/api/tags
```

### Image generation is slow

1. Run `./run-fast.sh` instead of reload mode.
2. Generate a small 512×512 test first.
3. Compare the terminal `from_pretrained` and `image inference` timings.
4. On Intel Mac use SDXL only.
5. Keep NumPy below 2 with PyTorch 2.2.2.
6. Watch Activity Monitor → GPU History and Memory while generating.

### Clear local data

Stop the server first, then remove only what you want to reset:

```bash
rm -f data/studio.db
rm -f generated/*.png
rm -f uploads/chat/*.png
```

## 13. Tests

```bash
pytest -q
```
