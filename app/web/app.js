const state = {
    activeView: "chatView",
    conversationId: null,
    conversations: [],
    health: null,
    models: [],
    imageProfiles: [],
    attachedImage: null,
    streamAbortController: null,
    isStreaming: false,
};

const $ = (selector) => document.querySelector(selector);
const $$ = (selector) => [...document.querySelectorAll(selector)];

const refs = {
    sidebar: $("#sidebar"),
    mobileSidebarButton: $("#mobileSidebarButton"),
    workspaceTitle: $("#workspaceTitle"),
    healthBadge: $("#healthBadge"),
    ollamaDot: $("#ollamaDot"),
    sidebarStatusTitle: $("#sidebarStatusTitle"),
    sidebarStatusText: $("#sidebarStatusText"),
    toastContainer: $("#toastContainer"),
    conversationList: $("#conversationList"),
    refreshConversationsButton: $("#refreshConversationsButton"),
    newChatButton: $("#newChatButton"),
    chatModel: $("#chatModel"),
    refreshModelsButton: $("#refreshModelsButton"),
    systemPrompt: $("#systemPrompt"),
    temperature: $("#temperature"),
    researchEnabled: $("#researchEnabled"),
    researchSettingsButton: $("#researchSettingsButton"),
    researchPopover: $("#researchPopover"),
    researchMaxResults: $("#researchMaxResults"),
    researchFetchPages: $("#researchFetchPages"),
    researchComposerState: $("#researchComposerState"),
    googleProviderLabel: $("#googleProviderLabel"),
    chatSettingsButton: $("#chatSettingsButton"),
    chatSettingsPopover: $("#chatSettingsPopover"),
    chatWelcome: $("#chatWelcome"),
    chatMessages: $("#chatMessages"),
    chatForm: $("#chatForm"),
    chatMessage: $("#chatMessage"),
    chatImage: $("#chatImage"),
    chatAttachedPreview: $("#chatAttachedPreview"),
    chatAttachedPreviewImage: $("#chatAttachedPreviewImage"),
    chatAttachmentName: $("#chatAttachmentName"),
    clearImageButton: $("#clearImageButton"),
    sendChatButton: $("#sendChatButton"),
    stopChatButton: $("#stopChatButton"),
    messageTemplate: $("#messageTemplate"),
    generateForm: $("#generateForm"),
    imagePrompt: $("#imagePrompt"),
    imageNegativePrompt: $("#imageNegativePrompt"),
    imageModelProfile: $("#imageModelProfile"),
    imageModelDescription: $("#imageModelDescription"),
    imageAspectRatio: $("#imageAspectRatio"),
    imageSeed: $("#imageSeed"),
    imageSteps: $("#imageSteps"),
    imageGuidance: $("#imageGuidance"),
    enhancePrompt: $("#enhancePrompt"),
    customSizeEnabled: $("#customSizeEnabled"),
    customSizeFields: $("#customSizeFields"),
    imageWidth: $("#imageWidth"),
    imageHeight: $("#imageHeight"),
    previewPlanButton: $("#previewPlanButton"),
    imagePlanPreview: $("#imagePlanPreview"),
    generateButton: $("#generateButton"),
    imageStatusBox: $("#imageStatusBox"),
    unloadImageModelButton: $("#unloadImageModelButton"),
    refreshImagesButton: $("#refreshImagesButton"),
    gallery: $("#gallery"),
    emptyGallery: $("#emptyGallery"),
    imageCardTemplate: $("#imageCardTemplate"),
};

function showToast(message, type = "success", timeout = 4200) {
    const toast = document.createElement("div");
    toast.className = `toast ${type}`;
    toast.textContent = message;
    refs.toastContainer.appendChild(toast);
    window.setTimeout(() => toast.remove(), timeout);
}

async function parseJsonResponse(response) {
    const payload = await response.json().catch(() => ({}));
    if (!response.ok) {
        throw new Error(payload.detail || payload.message || `Request failed (${response.status})`);
    }
    return payload;
}

function escapeHtml(value = "") {
    return String(value)
        .replaceAll("&", "&amp;")
        .replaceAll("<", "&lt;")
        .replaceAll(">", "&gt;")
        .replaceAll('"', "&quot;")
        .replaceAll("'", "&#039;");
}

function inlineMarkdown(value = "") {
    let text = escapeHtml(value);
    const inlineCodes = [];
    text = text.replace(/`([^`\n]+)`/g, (_, code) => {
        const token = `@@INLINE_${inlineCodes.length}@@`;
        inlineCodes.push(`<code>${code}</code>`);
        return token;
    });
    text = text
        .replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>")
        .replace(/__([^_]+)__/g, "<strong>$1</strong>")
        .replace(/(?<!\*)\*([^*\n]+)\*(?!\*)/g, "<em>$1</em>")
        .replace(/\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)/g, '<a href="$2" target="_blank" rel="noreferrer">$1</a>');
    inlineCodes.forEach((code, index) => {
        text = text.replace(`@@INLINE_${index}@@`, code);
    });
    return text;
}

function renderMarkdown(value = "") {
    const source = String(value || "").replace(/\r\n/g, "\n");
    const codeBlocks = [];
    let text = source.replace(/```([^\n`]*)\n([\s\S]*?)```/g, (_, language, code) => {
        const token = `@@BLOCK_${codeBlocks.length}@@`;
        codeBlocks.push({ language: language.trim(), code });
        return token;
    });

    const lines = text.split("\n");
    const out = [];
    let paragraph = [];
    let listType = null;
    let tableRows = [];

    const flushParagraph = () => {
        if (!paragraph.length) return;
        out.push(`<p>${inlineMarkdown(paragraph.join(" "))}</p>`);
        paragraph = [];
    };
    const flushList = () => {
        if (!listType) return;
        out.push(`</${listType}>`);
        listType = null;
    };
    const flushTable = () => {
        if (!tableRows.length) return;
        const rows = tableRows.filter((row) => row.some((cell) => cell.trim()));
        if (rows.length >= 2 && rows[1].every((cell) => /^\s*:?-{3,}:?\s*$/.test(cell))) {
            const head = rows[0];
            const body = rows.slice(2);
            out.push('<div class="table-scroll"><table><thead><tr>');
            head.forEach((cell) => out.push(`<th>${inlineMarkdown(cell.trim())}</th>`));
            out.push('</tr></thead><tbody>');
            body.forEach((row) => {
                out.push('<tr>');
                row.forEach((cell) => out.push(`<td>${inlineMarkdown(cell.trim())}</td>`));
                out.push('</tr>');
            });
            out.push('</tbody></table></div>');
        } else {
            tableRows.forEach((row) => out.push(`<p>${inlineMarkdown(row.join(" | "))}</p>`));
        }
        tableRows = [];
    };

    for (let i = 0; i < lines.length; i += 1) {
        const line = lines[i];
        const trimmed = line.trim();
        if (/^@@BLOCK_\d+@@$/.test(trimmed)) {
            flushParagraph(); flushList(); flushTable();
            out.push(trimmed);
            continue;
        }
        if (!trimmed) {
            flushParagraph(); flushList(); flushTable();
            continue;
        }
        if (trimmed.includes("|") && trimmed.startsWith("|") && trimmed.endsWith("|")) {
            flushParagraph(); flushList();
            tableRows.push(trimmed.slice(1, -1).split("|"));
            continue;
        }
        flushTable();
        const heading = trimmed.match(/^(#{1,4})\s+(.+)$/);
        if (heading) {
            flushParagraph(); flushList();
            const level = Math.min(4, heading[1].length + 1);
            out.push(`<h${level}>${inlineMarkdown(heading[2])}</h${level}>`);
            continue;
        }
        if (/^(-{3,}|\*{3,})$/.test(trimmed)) {
            flushParagraph(); flushList(); out.push("<hr>"); continue;
        }
        if (trimmed.startsWith("> ")) {
            flushParagraph(); flushList();
            out.push(`<blockquote>${inlineMarkdown(trimmed.slice(2))}</blockquote>`);
            continue;
        }
        const ul = trimmed.match(/^[-*+]\s+(.+)$/);
        const ol = trimmed.match(/^\d+[.)]\s+(.+)$/);
        if (ul || ol) {
            flushParagraph();
            const wanted = ul ? "ul" : "ol";
            if (listType !== wanted) {
                flushList();
                listType = wanted;
                out.push(`<${wanted}>`);
            }
            out.push(`<li>${inlineMarkdown((ul || ol)[1])}</li>`);
            continue;
        }
        flushList();
        paragraph.push(trimmed);
    }
    flushParagraph(); flushList(); flushTable();

    let html = out.join("");
    codeBlocks.forEach((block, index) => {
        const lang = escapeHtml(block.language || "code");
        const code = escapeHtml(block.code.replace(/\n$/, ""));
        const replacement = `<div class="code-block"><div class="code-header"><span>${lang || "code"}</span><button type="button" class="copy-code-button">Copy</button></div><pre><code>${code}</code></pre></div>`;
        html = html.replace(`@@BLOCK_${index}@@`, replacement);
    });
    return html;
}

function activateRichContent(container) {
    container.querySelectorAll(".copy-code-button").forEach((button) => {
        if (button.dataset.bound === "1") return;
        button.dataset.bound = "1";
        button.addEventListener("click", async () => {
            const code = button.closest(".code-block")?.querySelector("code")?.innerText || "";
            try {
                await navigator.clipboard.writeText(code);
                button.textContent = "Copied";
                window.setTimeout(() => { button.textContent = "Copy"; }, 1200);
            } catch {
                button.textContent = "Copy failed";
            }
        });
    });
}

function relativeTime(isoString) {
    const date = new Date(isoString);
    const seconds = Math.max(1, Math.floor((Date.now() - date.getTime()) / 1000));
    if (seconds < 60) return "now";
    if (seconds < 3600) return `${Math.floor(seconds / 60)}m`;
    if (seconds < 86400) return `${Math.floor(seconds / 3600)}h`;
    if (seconds < 604800) return `${Math.floor(seconds / 86400)}d`;
    return date.toLocaleDateString();
}

function switchView(viewId) {
    state.activeView = viewId;
    $$(".view").forEach((view) => view.classList.toggle("active", view.id === viewId));
    $$(".nav-item").forEach((item) => item.classList.toggle("active", item.dataset.view === viewId));
    refs.workspaceTitle.textContent = viewId === "chatView" ? "AI Chat" : "Image Studio";
    refs.sidebar.classList.remove("open");
}

function togglePopover(popover) {
    [refs.researchPopover, refs.chatSettingsPopover].forEach((item) => {
        if (item !== popover) item.classList.add("hidden");
    });
    popover.classList.toggle("hidden");
}

function setImageStatus(message, isError = false) {
    refs.imageStatusBox.textContent = message;
    refs.imageStatusBox.classList.remove("hidden", "error");
    if (isError) refs.imageStatusBox.classList.add("error");
}

function clearImageStatus() {
    refs.imageStatusBox.classList.add("hidden");
    refs.imageStatusBox.classList.remove("error");
}

function updateChatInputState() {
    const hasContent = Boolean(refs.chatMessage.value.trim() || state.attachedImage);
    refs.sendChatButton.disabled = !hasContent || state.isStreaming || !refs.chatModel.value;
    refs.researchComposerState.textContent = refs.researchEnabled.checked
        ? "Research enabled"
        : "Local model only";
    refs.researchComposerState.classList.toggle("active", refs.researchEnabled.checked);
}

function autoResizeComposer() {
    refs.chatMessage.style.height = "auto";
    refs.chatMessage.style.height = `${Math.min(refs.chatMessage.scrollHeight, 180)}px`;
}

async function loadHealth() {
    try {
        const response = await fetch("/api/v1/health");
        const data = await parseJsonResponse(response);
        state.health = data;
        const ollamaState = data.ollama_available ? "Ollama ready" : "Ollama offline";
        const imageState = data.image_model_loaded
            ? `Image: ${data.active_image_profile || "loaded"}`
            : "Image model lazy-load";
        refs.healthBadge.textContent = `${data.image_device.toUpperCase()} · ${ollamaState} · ${imageState}`;
        refs.ollamaDot.className = `status-dot ${data.ollama_available ? "ready" : "error"}`;
        refs.sidebarStatusTitle.textContent = data.ollama_available ? "Local services ready" : "Ollama needs attention";
        refs.sidebarStatusText.textContent = `${data.image_device.toUpperCase()} · Research ${data.research_enabled ? "on" : "off"}`;

        const googleInput = refs.googleProviderLabel.querySelector("input");
        googleInput.disabled = !data.google_search_available;
        refs.googleProviderLabel.classList.toggle("disabled", !data.google_search_available);
        refs.googleProviderLabel.title = data.google_search_available
            ? "Google Programmable Search configured"
            : "Optional Google API credentials are not configured; use Web search instead.";
    } catch (error) {
        refs.healthBadge.textContent = "API unavailable";
        refs.ollamaDot.className = "status-dot error";
        refs.sidebarStatusTitle.textContent = "Backend unavailable";
        refs.sidebarStatusText.textContent = "Start FastAPI to continue";
    }
}

async function loadModels() {
    refs.chatModel.innerHTML = '<option value="">Loading local models…</option>';
    try {
        const response = await fetch("/api/v1/chat/models");
        const data = await parseJsonResponse(response);
        state.models = data.models || [];
        refs.chatModel.replaceChildren();
        if (!state.models.length) {
            refs.chatModel.innerHTML = '<option value="">No Ollama models installed</option>';
            updateChatInputState();
            return;
        }
        for (const item of state.models) {
            const option = document.createElement("option");
            option.value = item.name;
            const capabilities = item.capabilities?.length ? ` · ${item.capabilities.join(", ")}` : "";
            option.textContent = `${item.name}${capabilities}`;
            refs.chatModel.appendChild(option);
        }
        const preferredNames = ["qwen3.5:4b", "gemma3:4b", "qwen3:4b", "llama3.2:3b"];
        const preferred = preferredNames
            .map((name) => state.models.find((item) => item.name === name || item.name.startsWith(name)))
            .find(Boolean);
        if (preferred) refs.chatModel.value = preferred.name;
        updateChatInputState();
    } catch (error) {
        refs.chatModel.innerHTML = '<option value="">Ollama unavailable</option>';
        showToast(error.message, "error", 6000);
    }
}

async function loadConversations() {
    try {
        const response = await fetch("/api/v1/conversations?limit=100");
        state.conversations = await parseJsonResponse(response);
        renderConversations();
    } catch (error) {
        showToast(`Could not load conversations: ${error.message}`, "error");
    }
}

function renderConversations() {
    refs.conversationList.replaceChildren();
    if (!state.conversations.length) {
        const empty = document.createElement("div");
        empty.className = "conversation-item";
        empty.innerHTML = '<div class="conversation-copy"><strong>No conversations yet</strong><span>Start a new chat</span></div>';
        refs.conversationList.appendChild(empty);
        return;
    }

    for (const item of state.conversations) {
        const row = document.createElement("div");
        row.className = `conversation-item ${state.conversationId === item.id ? "active" : ""}`;
        row.innerHTML = `
            <div class="conversation-copy">
                <strong>${escapeHtml(item.title)}</strong>
                <span>${item.message_count} messages · ${relativeTime(item.updated_at)}</span>
            </div>
            <div class="conversation-actions">
                <button class="conversation-rename icon-button" type="button" title="Rename conversation">✎</button>
                <button class="conversation-delete icon-button" type="button" title="Delete conversation">×</button>
            </div>
        `;
        row.querySelector(".conversation-copy").addEventListener("click", () => loadConversation(item.id));
        row.querySelector(".conversation-rename").addEventListener("click", async (event) => {
            event.stopPropagation();
            const nextTitle = window.prompt("Rename conversation", item.title);
            if (!nextTitle || !nextTitle.trim() || nextTitle.trim() === item.title) return;
            try {
                const response = await fetch(`/api/v1/conversations/${item.id}`, {
                    method: "PATCH",
                    headers: { "Content-Type": "application/json" },
                    body: JSON.stringify({ title: nextTitle.trim() }),
                });
                await parseJsonResponse(response);
                await loadConversations();
                showToast("Conversation renamed.");
            } catch (error) {
                showToast(error.message, "error");
            }
        });
        row.querySelector(".conversation-delete").addEventListener("click", async (event) => {
            event.stopPropagation();
            if (!window.confirm(`Delete “${item.title}”?`)) return;
            try {
                const response = await fetch(`/api/v1/conversations/${item.id}`, { method: "DELETE" });
                if (!response.ok) await parseJsonResponse(response);
                if (state.conversationId === item.id) resetConversationUi();
                await loadConversations();
                showToast("Conversation deleted.");
            } catch (error) {
                showToast(error.message, "error");
            }
        });
        refs.conversationList.appendChild(row);
    }
}

function resetConversationUi() {
    state.conversationId = null;
    refs.chatMessages.replaceChildren();
    refs.chatWelcome.classList.remove("hidden");
    refs.chatMessage.value = "";
    autoResizeComposer();
    clearAttachment();
    renderConversations();
    updateChatInputState();
}

async function loadConversation(id) {
    if (state.isStreaming) return;
    try {
        const response = await fetch(`/api/v1/conversations/${id}`);
        const conversation = await parseJsonResponse(response);
        state.conversationId = conversation.id;
        refs.chatMessages.replaceChildren();
        refs.chatWelcome.classList.add("hidden");
        if (conversation.model && [...refs.chatModel.options].some((o) => o.value === conversation.model)) {
            refs.chatModel.value = conversation.model;
        }
        if (conversation.system_prompt) refs.systemPrompt.value = conversation.system_prompt;
        for (const item of conversation.messages) {
            renderMessage(item.role, item.content, item.sources || [], item.attachments || []);
        }
        renderConversations();
        switchView("chatView");
        scrollChatToBottom();
        updateChatInputState();
    } catch (error) {
        showToast(error.message, "error");
    }
}

function renderAttachments(container, attachments = []) {
    container.replaceChildren();
    if (!attachments?.length) {
        container.classList.add("hidden");
        return;
    }
    for (const attachment of attachments) {
        const link = document.createElement("a");
        link.className = "message-attachment";
        link.href = attachment.url;
        link.target = "_blank";
        link.rel = "noreferrer";
        const img = document.createElement("img");
        img.src = attachment.url;
        img.alt = attachment.original_name || "Conversation image";
        const caption = document.createElement("span");
        caption.textContent = attachment.original_name || "Attached image";
        link.append(img, caption);
        container.appendChild(link);
    }
    container.classList.remove("hidden");
}

function renderMessage(role, content = "", sources = [], attachments = []) {
    refs.chatWelcome.classList.add("hidden");
    const fragment = refs.messageTemplate.content.cloneNode(true);
    const row = fragment.querySelector(".message-row");
    const meta = fragment.querySelector(".message-meta");
    const bubble = fragment.querySelector(".message-bubble");
    row.classList.add(role);
    meta.textContent = role === "assistant" ? "AI Studio" : "You";
    bubble.innerHTML = renderMarkdown(content);
    refs.chatMessages.appendChild(fragment);
    const renderedRow = refs.chatMessages.lastElementChild;
    const handle = {
        row: renderedRow,
        bubble: renderedRow.querySelector(".message-bubble"),
        attachments: renderedRow.querySelector(".message-attachments"),
        sources: renderedRow.querySelector(".message-sources"),
        content,
    };
    renderAttachments(handle.attachments, attachments);
    if (sources?.length) renderSources(handle.sources, sources);
    activateRichContent(handle.bubble);
    scrollChatToBottom();
    return handle;
}

function renderSources(container, sources) {
    container.replaceChildren();
    if (!sources?.length) {
        container.classList.add("hidden");
        return;
    }
    const heading = document.createElement("div");
    heading.className = "sources-heading";
    heading.textContent = `Sources · ${sources.length}`;
    container.appendChild(heading);

    sources.forEach((source, index) => {
        const link = document.createElement("a");
        link.className = "source-card";
        link.href = source.url;
        link.target = "_blank";
        link.rel = "noreferrer";
        let hostname = "source";
        try { hostname = new URL(source.url).hostname.replace(/^www\./, ""); } catch {}
        link.innerHTML = `
            <span class="source-index">${index + 1}</span>
            <div><strong>${escapeHtml(source.title)}</strong><span>${escapeHtml(hostname)}</span></div>
            <span class="source-type">${escapeHtml(source.source)}</span>
        `;
        container.appendChild(link);
    });
    container.classList.remove("hidden");
}

function scrollChatToBottom() {
    const stage = $(".chat-stage");
    window.requestAnimationFrame(() => { stage.scrollTop = stage.scrollHeight; });
}

function clearAttachment() {
    state.attachedImage = null;
    refs.chatImage.value = "";
    refs.chatAttachedPreviewImage.removeAttribute("src");
    refs.chatAttachedPreview.classList.add("hidden");
    updateChatInputState();
}

async function handleChatImage(file) {
    if (!file) return;
    if (!file.type.startsWith("image/")) {
        showToast("Please select a valid image.", "error");
        refs.chatImage.value = "";
        return;
    }
    const maxMb = Number(state.health?.max_upload_mb || 12);
    if (file.size > maxMb * 1024 * 1024) {
        showToast(`Image is larger than ${maxMb} MB.`, "error");
        refs.chatImage.value = "";
        return;
    }
    refs.chatAttachmentName.textContent = "Uploading image…";
    refs.chatAttachedPreview.classList.remove("hidden");
    try {
        const form = new FormData();
        form.append("file", file);
        const response = await fetch("/api/v1/uploads/chat-image", {
            method: "POST",
            body: form,
        });
        const attachment = await parseJsonResponse(response);
        state.attachedImage = attachment;
        refs.chatAttachedPreviewImage.src = attachment.url;
        refs.chatAttachmentName.textContent = attachment.original_name;
        const currentModel = state.models.find((item) => item.name === refs.chatModel.value);
        const currentHasVision = currentModel?.capabilities?.some((capability) => capability.toLowerCase().includes("vision"));
        if (!currentHasVision) {
            const visionModel = state.models.find((item) => item.capabilities?.some((capability) => capability.toLowerCase().includes("vision")));
            if (visionModel) refs.chatModel.value = visionModel.name;
        }
        showToast("Image attached to this conversation. A vision-capable model is required.");
        updateChatInputState();
    } catch (error) {
        clearAttachment();
        showToast(error.message, "error", 6000);
    }
}

function selectedResearchProviders() {
    return $$(".research-provider:checked:not(:disabled)").map((item) => item.value);
}

function chatPayload(message) {
    return {
        model: refs.chatModel.value,
        conversation_id: state.conversationId,
        message,
        system_prompt: refs.systemPrompt.value.trim() || null,
        attachment_ids: state.attachedImage ? [state.attachedImage.id] : [],
        temperature: refs.temperature.value ? Number(refs.temperature.value) : null,
        research: {
            enabled: refs.researchEnabled.checked,
            providers: selectedResearchProviders(),
            max_results: Number(refs.researchMaxResults.value || 8),
            fetch_pages: refs.researchFetchPages.checked,
        },
    };
}

function parseSseBlock(block) {
    let event = "message";
    const dataLines = [];
    for (const line of block.split("\n")) {
        if (line.startsWith("event:")) event = line.slice(6).trim();
        if (line.startsWith("data:")) dataLines.push(line.slice(5).trimStart());
    }
    const raw = dataLines.join("\n");
    return { event, data: raw ? JSON.parse(raw) : {} };
}

async function sendChat(message) {
    if (!message || state.isStreaming) return;
    if (!refs.chatModel.value) {
        showToast("Select an Ollama model first.", "error");
        return;
    }

    const pendingAttachments = state.attachedImage ? [state.attachedImage] : [];
    renderMessage("user", message, [], pendingAttachments);
    const assistant = renderMessage("assistant", "");
    assistant.bubble.innerHTML = '<span style="color:var(--soft)">Thinking…</span>';

    state.isStreaming = true;
    refs.sendChatButton.disabled = true;
    refs.stopChatButton.classList.remove("hidden");
    refs.chatMessage.value = "";
    autoResizeComposer();
    state.streamAbortController = new AbortController();
    let finalText = "";

    try {
        const response = await fetch("/api/v1/chat/stream", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(chatPayload(message)),
            signal: state.streamAbortController.signal,
        });
        if (!response.ok) {
            const payload = await response.json().catch(() => ({}));
            throw new Error(payload.detail || "Chat request failed.");
        }
        if (!response.body) throw new Error("Streaming is not supported in this browser.");

        const reader = response.body.getReader();
        const decoder = new TextDecoder();
        let buffer = "";

        while (true) {
            const { value, done } = await reader.read();
            if (done) break;
            buffer += decoder.decode(value, { stream: true });
            let boundary;
            while ((boundary = buffer.indexOf("\n\n")) >= 0) {
                const block = buffer.slice(0, boundary);
                buffer = buffer.slice(boundary + 2);
                if (!block.trim()) continue;
                const packet = parseSseBlock(block);
                if (packet.event === "meta") {
                    state.conversationId = packet.data.conversation_id;
                    clearAttachment();
                    renderSources(assistant.sources, packet.data.sources || []);
                    if (packet.data.research_errors?.length) {
                        showToast(`Some research providers failed: ${packet.data.research_errors.join(" · ")}`, "error", 6500);
                    }
                } else if (packet.event === "token") {
                    finalText += packet.data.content || "";
                    assistant.bubble.innerHTML = renderMarkdown(finalText);
                    activateRichContent(assistant.bubble);
                    scrollChatToBottom();
                } else if (packet.event === "error") {
                    throw new Error(packet.data.message || "Streaming failed.");
                }
            }
        }

        if (!finalText) assistant.bubble.innerHTML = renderMarkdown("No response content returned.");
        activateRichContent(assistant.bubble);
        await loadConversations();
    } catch (error) {
        if (error.name === "AbortError") {
            assistant.bubble.innerHTML = renderMarkdown(finalText || "Generation stopped.");
            activateRichContent(assistant.bubble);
            showToast("Response stopped.");
        } else {
            assistant.bubble.innerHTML = renderMarkdown(`Error: ${error.message}`);
            activateRichContent(assistant.bubble);
            showToast(error.message, "error", 6500);
        }
    } finally {
        state.isStreaming = false;
        state.streamAbortController = null;
        refs.stopChatButton.classList.add("hidden");
        updateChatInputState();
        refs.chatMessage.focus();
    }
}

async function loadImageProfiles() {
    try {
        const response = await fetch("/api/v1/images/models");
        const data = await parseJsonResponse(response);
        state.imageProfiles = data.profiles || [];
        refs.imageModelProfile.replaceChildren();
        for (const profile of state.imageProfiles) {
            const option = document.createElement("option");
            option.value = profile.key;
            option.textContent = `${profile.label}${profile.gated ? " · gated" : ""}`;
            refs.imageModelProfile.appendChild(option);
        }
        refs.imageModelProfile.value = data.default_profile;
        updateImageProfileDescription();
    } catch (error) {
        refs.imageModelProfile.innerHTML = '<option value="">Could not load models</option>';
        refs.imageModelDescription.textContent = error.message;
    }
}

function updateImageProfileDescription() {
    const profile = state.imageProfiles.find((item) => item.key === refs.imageModelProfile.value);
    if (!profile) return;
    refs.imageModelDescription.textContent = `${profile.description} ${profile.recommended_for}`;
    refs.imageSteps.placeholder = `Default ${profile.default_steps}`;
    refs.imageGuidance.placeholder = `Default ${profile.default_guidance}`;
}

function buildImageRequest() {
    const body = {
        prompt: refs.imagePrompt.value.trim(),
        negative_prompt: refs.imageNegativePrompt.value.trim() || null,
        model_profile: refs.imageModelProfile.value || null,
        aspect_ratio: refs.imageAspectRatio.value || null,
        steps: refs.imageSteps.value ? Number(refs.imageSteps.value) : null,
        guidance_scale: refs.imageGuidance.value ? Number(refs.imageGuidance.value) : null,
        seed: refs.imageSeed.value ? Number(refs.imageSeed.value) : null,
        enhance_prompt: refs.enhancePrompt.checked,
    };
    if (refs.customSizeEnabled.checked) {
        body.width = Number(refs.imageWidth.value);
        body.height = Number(refs.imageHeight.value);
    }
    return body;
}

async function previewImagePlan() {
    const body = buildImageRequest();
    if (!body.prompt) {
        showToast("Enter an image prompt first.", "error");
        return;
    }
    refs.previewPlanButton.disabled = true;
    refs.imagePlanPreview.textContent = "Planning…";
    refs.imagePlanPreview.classList.remove("hidden");
    try {
        const response = await fetch("/api/v1/images/plan", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(body),
        });
        const plan = await parseJsonResponse(response);
        refs.imagePlanPreview.textContent = JSON.stringify(plan, null, 2);
    } catch (error) {
        refs.imagePlanPreview.textContent = `Error: ${error.message}`;
    } finally {
        refs.previewPlanButton.disabled = false;
    }
}

async function generateImage() {
    const body = buildImageRequest();
    if (!body.prompt) {
        showToast("Enter an image prompt.", "error");
        return;
    }
    clearImageStatus();
    refs.generateButton.disabled = true;
    refs.generateButton.textContent = "Generating…";
    setImageStatus("Preparing the prompt and running the selected local image model. The first run may download several GB of model weights.");
    try {
        const response = await fetch("/api/v1/images/generate", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(body),
        });
        const result = await parseJsonResponse(response);
        setImageStatus(`Generated successfully with ${result.model_profile} · ${result.width}×${result.height} · seed ${result.seed}.`);
        showToast("Image generated successfully.");
        await Promise.all([loadImages(), loadHealth()]);
    } catch (error) {
        setImageStatus(error.message, true);
        showToast(error.message, "error", 7000);
    } finally {
        refs.generateButton.disabled = false;
        refs.generateButton.textContent = "Generate image";
    }
}

function buildImageCard(item) {
    const fragment = refs.imageCardTemplate.content.cloneNode(true);
    const card = fragment.querySelector(".image-card");
    const link = fragment.querySelector(".image-preview-link");
    const image = fragment.querySelector(".generated-image");
    const download = fragment.querySelector(".download-button");
    const regenerate = fragment.querySelector(".regenerate-button");
    const remove = fragment.querySelector(".delete-button");

    card.dataset.id = item.id;
    link.href = item.image_url;
    image.src = `${item.image_url}?seed=${item.seed}`;
    image.alt = item.prompt;
    image.style.aspectRatio = `${item.width} / ${item.height}`;
    download.href = item.image_url;
    download.download = item.filename;
    fragment.querySelector(".image-ratio-chip").textContent = item.aspect_ratio;
    fragment.querySelector(".visual-type-chip").textContent = item.visual_type;
    fragment.querySelector(".image-model-chip").textContent = item.model_profile;
    fragment.querySelector(".image-card-prompt").textContent = item.prompt;
    fragment.querySelector(".effective-prompt").textContent = item.effective_prompt;
    fragment.querySelector(".image-size").textContent = `${item.width}×${item.height}`;
    fragment.querySelector(".image-seed").textContent = item.seed;
    fragment.querySelector(".image-device").textContent = item.device.toUpperCase();

    regenerate.addEventListener("click", async () => {
        regenerate.disabled = true;
        setImageStatus("Regenerating with a new random seed…");
        try {
            const response = await fetch(`/api/v1/images/${item.id}/regenerate`, {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({}),
            });
            await parseJsonResponse(response);
            showToast("New variation generated.");
            await Promise.all([loadImages(), loadHealth()]);
            setImageStatus("Regeneration complete.");
        } catch (error) {
            setImageStatus(error.message, true);
            showToast(error.message, "error", 6500);
        } finally {
            regenerate.disabled = false;
        }
    });

    remove.addEventListener("click", async () => {
        if (!window.confirm("Delete this generated image and its history record?")) return;
        remove.disabled = true;
        try {
            const response = await fetch(`/api/v1/images/${item.id}`, { method: "DELETE" });
            if (!response.ok) await parseJsonResponse(response);
            showToast("Image deleted.");
            await loadImages();
        } catch (error) {
            showToast(error.message, "error");
            remove.disabled = false;
        }
    });

    return fragment;
}

async function loadImages() {
    try {
        const response = await fetch("/api/v1/images?limit=60");
        const images = await parseJsonResponse(response);
        refs.gallery.replaceChildren();
        refs.emptyGallery.classList.toggle("hidden", images.length > 0);
        for (const item of images) refs.gallery.appendChild(buildImageCard(item));
    } catch (error) {
        setImageStatus(`Could not load image history: ${error.message}`, true);
    }
}

// ---------------------------------------------------------------------------
// Events
// ---------------------------------------------------------------------------

$$(".nav-item").forEach((item) => item.addEventListener("click", () => switchView(item.dataset.view)));
refs.mobileSidebarButton.addEventListener("click", () => refs.sidebar.classList.toggle("open"));
refs.newChatButton.addEventListener("click", () => {
    if (state.streamAbortController) state.streamAbortController.abort();
    resetConversationUi();
    switchView("chatView");
    refs.chatMessage.focus();
});
refs.refreshConversationsButton.addEventListener("click", loadConversations);
refs.researchSettingsButton.addEventListener("click", () => togglePopover(refs.researchPopover));
refs.chatSettingsButton.addEventListener("click", () => togglePopover(refs.chatSettingsPopover));
$$('[data-close]').forEach((button) => button.addEventListener("click", () => $(`#${button.dataset.close}`).classList.add("hidden")));
refs.researchEnabled.addEventListener("change", updateChatInputState);
refs.chatModel.addEventListener("change", updateChatInputState);
refs.refreshModelsButton.addEventListener("click", loadModels);
refs.chatMessage.addEventListener("input", () => { autoResizeComposer(); updateChatInputState(); });
refs.chatMessage.addEventListener("keydown", (event) => {
    if (event.key === "Enter" && !event.shiftKey) {
        event.preventDefault();
        if (!refs.sendChatButton.disabled) refs.chatForm.requestSubmit();
    }
});
refs.chatForm.addEventListener("submit", async (event) => {
    event.preventDefault();
    const typed = refs.chatMessage.value.trim();
    const message = typed || (state.attachedImage ? "Describe this image." : "");
    await sendChat(message);
});
refs.stopChatButton.addEventListener("click", () => state.streamAbortController?.abort());
refs.chatImage.addEventListener("change", () => handleChatImage(refs.chatImage.files?.[0]));
refs.clearImageButton.addEventListener("click", clearAttachment);

$$(".prompt-suggestion").forEach((button) => button.addEventListener("click", () => {
    if (button.dataset.viewTarget) {
        switchView(button.dataset.viewTarget);
        refs.imagePrompt.value = button.dataset.imagePrompt || "";
        refs.imagePrompt.focus();
        return;
    }
    refs.chatMessage.value = button.dataset.prompt || "";
    autoResizeComposer();
    updateChatInputState();
    refs.chatMessage.focus();
}));

$$("[data-image-template]").forEach((button) => button.addEventListener("click", () => {
    refs.imagePrompt.value = button.dataset.imageTemplate;
    refs.imagePrompt.focus();
    refs.imagePrompt.setSelectionRange(refs.imagePrompt.value.length, refs.imagePrompt.value.length);
}));

refs.imageModelProfile.addEventListener("change", updateImageProfileDescription);
refs.customSizeEnabled.addEventListener("change", () => refs.customSizeFields.classList.toggle("hidden", !refs.customSizeEnabled.checked));
refs.previewPlanButton.addEventListener("click", previewImagePlan);
refs.generateForm.addEventListener("submit", async (event) => { event.preventDefault(); await generateImage(); });
refs.refreshImagesButton.addEventListener("click", loadImages);
refs.unloadImageModelButton.addEventListener("click", async () => {
    refs.unloadImageModelButton.disabled = true;
    try {
        const response = await fetch("/api/v1/images/models/unload", { method: "POST" });
        if (!response.ok) await parseJsonResponse(response);
        showToast("Image model unloaded from memory.");
        await loadHealth();
    } catch (error) {
        showToast(error.message, "error");
    } finally {
        refs.unloadImageModelButton.disabled = false;
    }
});

document.addEventListener("click", (event) => {
    const targets = [
        [refs.researchPopover, refs.researchSettingsButton],
        [refs.chatSettingsPopover, refs.chatSettingsButton],
    ];
    for (const [popover, trigger] of targets) {
        if (!popover.classList.contains("hidden") && !popover.contains(event.target) && !trigger.contains(event.target)) {
            popover.classList.add("hidden");
        }
    }
});

async function initialize() {
    updateChatInputState();
    autoResizeComposer();
    await loadHealth();
    await Promise.allSettled([
        loadModels(),
        loadConversations(),
        loadImageProfiles(),
        loadImages(),
    ]);
}

initialize();
