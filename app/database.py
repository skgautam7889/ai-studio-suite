from __future__ import annotations

import json
import sqlite3
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path

from app.schemas import (
    AttachmentRecord,
    ConversationDetail,
    ConversationSummary,
    ImageRecord,
    ResearchResult,
    StoredMessage,
)


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def dt_to_text(value: datetime) -> str:
    return value.astimezone(timezone.utc).isoformat()


def text_to_dt(value: str) -> datetime:
    return datetime.fromisoformat(value)


class Database:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.path, timeout=30, check_same_thread=False)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA journal_mode=WAL")
        connection.execute("PRAGMA foreign_keys=ON")
        return connection

    def _initialize(self) -> None:
        with self._lock, self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS conversations (
                    id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    model TEXT,
                    system_prompt TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS messages (
                    id TEXT PRIMARY KEY,
                    conversation_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    sources_json TEXT NOT NULL DEFAULT '[]',
                    created_at TEXT NOT NULL,
                    FOREIGN KEY(conversation_id) REFERENCES conversations(id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_messages_conversation
                ON messages(conversation_id, created_at);

                CREATE TABLE IF NOT EXISTS message_attachments (
                    id TEXT PRIMARY KEY,
                    message_id TEXT,
                    original_name TEXT NOT NULL,
                    stored_name TEXT NOT NULL,
                    mime_type TEXT NOT NULL,
                    size_bytes INTEGER NOT NULL,
                    url TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY(message_id) REFERENCES messages(id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_attachments_message
                ON message_attachments(message_id, created_at);

                CREATE TABLE IF NOT EXISTS image_generations (
                    id TEXT PRIMARY KEY,
                    prompt TEXT NOT NULL,
                    effective_prompt TEXT NOT NULL,
                    negative_prompt TEXT,
                    visual_type TEXT NOT NULL,
                    aspect_ratio TEXT NOT NULL,
                    planner_used INTEGER NOT NULL,
                    model_profile TEXT NOT NULL,
                    model_id TEXT NOT NULL,
                    width INTEGER NOT NULL,
                    height INTEGER NOT NULL,
                    steps INTEGER NOT NULL,
                    guidance_scale REAL NOT NULL,
                    seed INTEGER NOT NULL,
                    filename TEXT NOT NULL,
                    image_url TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    device TEXT NOT NULL,
                    regenerated_from TEXT
                );

                CREATE INDEX IF NOT EXISTS idx_images_created
                ON image_generations(created_at DESC);
                """
            )

    # ------------------------------------------------------------------
    # Conversations
    # ------------------------------------------------------------------

    def create_conversation(
        self,
        *,
        title: str,
        model: str | None = None,
        system_prompt: str | None = None,
    ) -> ConversationSummary:
        conversation_id = uuid.uuid4().hex
        now = utc_now()
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO conversations(id, title, model, system_prompt, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (conversation_id, title, model, system_prompt, dt_to_text(now), dt_to_text(now)),
            )
        return ConversationSummary(
            id=conversation_id,
            title=title,
            model=model,
            created_at=now,
            updated_at=now,
            message_count=0,
        )

    def list_conversations(self, limit: int = 100) -> list[ConversationSummary]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                """
                SELECT c.id, c.title, c.model, c.created_at, c.updated_at,
                       COUNT(m.id) AS message_count
                FROM conversations c
                LEFT JOIN messages m ON m.conversation_id = c.id
                GROUP BY c.id
                ORDER BY c.updated_at DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [
            ConversationSummary(
                id=row["id"],
                title=row["title"],
                model=row["model"],
                created_at=text_to_dt(row["created_at"]),
                updated_at=text_to_dt(row["updated_at"]),
                message_count=row["message_count"],
            )
            for row in rows
        ]

    def _attachment_from_row(self, row: sqlite3.Row) -> AttachmentRecord:
        return AttachmentRecord(
            id=row["id"],
            message_id=row["message_id"],
            original_name=row["original_name"],
            stored_name=row["stored_name"],
            mime_type=row["mime_type"],
            size_bytes=row["size_bytes"],
            url=row["url"],
            created_at=text_to_dt(row["created_at"]),
        )

    def get_conversation(self, conversation_id: str) -> ConversationDetail | None:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM conversations WHERE id = ?", (conversation_id,)
            ).fetchone()
            if row is None:
                return None
            message_rows = conn.execute(
                "SELECT * FROM messages WHERE conversation_id = ? ORDER BY created_at ASC",
                (conversation_id,),
            ).fetchall()
            attachment_rows = conn.execute(
                """
                SELECT a.*
                FROM message_attachments a
                JOIN messages m ON m.id = a.message_id
                WHERE m.conversation_id = ?
                ORDER BY a.created_at ASC
                """,
                (conversation_id,),
            ).fetchall()

        attachments_by_message: dict[str, list[AttachmentRecord]] = {}
        for attachment_row in attachment_rows:
            attachment = self._attachment_from_row(attachment_row)
            if attachment.message_id:
                attachments_by_message.setdefault(attachment.message_id, []).append(attachment)

        messages: list[StoredMessage] = []
        for item in message_rows:
            raw_sources = json.loads(item["sources_json"] or "[]")
            messages.append(
                StoredMessage(
                    id=item["id"],
                    conversation_id=item["conversation_id"],
                    role=item["role"],
                    content=item["content"],
                    sources=[ResearchResult.model_validate(value) for value in raw_sources],
                    attachments=attachments_by_message.get(item["id"], []),
                    created_at=text_to_dt(item["created_at"]),
                )
            )

        return ConversationDetail(
            id=row["id"],
            title=row["title"],
            model=row["model"],
            system_prompt=row["system_prompt"],
            created_at=text_to_dt(row["created_at"]),
            updated_at=text_to_dt(row["updated_at"]),
            message_count=len(messages),
            messages=messages,
        )

    def update_conversation(
        self,
        conversation_id: str,
        *,
        title: str | None = None,
        model: str | None = None,
        system_prompt: str | None = None,
    ) -> ConversationSummary | None:
        now = utc_now()
        with self._lock, self._connect() as conn:
            existing = conn.execute(
                "SELECT * FROM conversations WHERE id = ?", (conversation_id,)
            ).fetchone()
            if existing is None:
                return None
            conn.execute(
                """
                UPDATE conversations
                SET title = ?, model = ?, system_prompt = ?, updated_at = ?
                WHERE id = ?
                """,
                (
                    title if title is not None else existing["title"],
                    model if model is not None else existing["model"],
                    system_prompt if system_prompt is not None else existing["system_prompt"],
                    dt_to_text(now),
                    conversation_id,
                ),
            )
            count = conn.execute(
                "SELECT COUNT(*) AS count FROM messages WHERE conversation_id = ?",
                (conversation_id,),
            ).fetchone()["count"]
        return ConversationSummary(
            id=conversation_id,
            title=title if title is not None else existing["title"],
            model=model if model is not None else existing["model"],
            created_at=text_to_dt(existing["created_at"]),
            updated_at=now,
            message_count=count,
        )

    def update_conversation_settings(
        self,
        conversation_id: str,
        *,
        model: str | None,
        system_prompt: str | None,
    ) -> None:
        self.update_conversation(
            conversation_id,
            model=model,
            system_prompt=system_prompt,
        )

    def add_message(
        self,
        conversation_id: str,
        *,
        role: str,
        content: str,
        sources: list[ResearchResult] | None = None,
        attachment_ids: list[str] | None = None,
    ) -> StoredMessage:
        message_id = uuid.uuid4().hex
        now = utc_now()
        sources = sources or []
        attachment_ids = list(dict.fromkeys(attachment_ids or []))[:4]
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO messages(id, conversation_id, role, content, sources_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    message_id,
                    conversation_id,
                    role,
                    content,
                    json.dumps([source.model_dump(mode="json") for source in sources], ensure_ascii=False),
                    dt_to_text(now),
                ),
            )
            if attachment_ids:
                placeholders = ",".join("?" for _ in attachment_ids)
                conn.execute(
                    f"""
                    UPDATE message_attachments
                    SET message_id = ?
                    WHERE id IN ({placeholders}) AND message_id IS NULL
                    """,
                    (message_id, *attachment_ids),
                )
            conn.execute(
                "UPDATE conversations SET updated_at = ? WHERE id = ?",
                (dt_to_text(now), conversation_id),
            )
            rows = conn.execute(
                "SELECT * FROM message_attachments WHERE message_id = ? ORDER BY created_at ASC",
                (message_id,),
            ).fetchall()
        return StoredMessage(
            id=message_id,
            conversation_id=conversation_id,
            role=role,
            content=content,
            sources=sources,
            attachments=[self._attachment_from_row(row) for row in rows],
            created_at=now,
        )

    def delete_conversation(self, conversation_id: str) -> tuple[bool, list[str]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                """
                SELECT a.stored_name
                FROM message_attachments a
                JOIN messages m ON m.id = a.message_id
                WHERE m.conversation_id = ?
                """,
                (conversation_id,),
            ).fetchall()
            cursor = conn.execute("DELETE FROM conversations WHERE id = ?", (conversation_id,))
            return cursor.rowcount > 0, [row["stored_name"] for row in rows]

    # ------------------------------------------------------------------
    # Chat attachments
    # ------------------------------------------------------------------

    def create_attachment(
        self,
        *,
        original_name: str,
        stored_name: str,
        mime_type: str,
        size_bytes: int,
        url: str,
    ) -> AttachmentRecord:
        attachment_id = uuid.uuid4().hex
        now = utc_now()
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO message_attachments(
                    id, message_id, original_name, stored_name, mime_type, size_bytes, url, created_at
                ) VALUES (?, NULL, ?, ?, ?, ?, ?, ?)
                """,
                (
                    attachment_id,
                    original_name,
                    stored_name,
                    mime_type,
                    size_bytes,
                    url,
                    dt_to_text(now),
                ),
            )
        return AttachmentRecord(
            id=attachment_id,
            message_id=None,
            original_name=original_name,
            stored_name=stored_name,
            mime_type=mime_type,
            size_bytes=size_bytes,
            url=url,
            created_at=now,
        )

    def get_attachments(self, attachment_ids: list[str]) -> list[AttachmentRecord]:
        ids = list(dict.fromkeys(attachment_ids))[:4]
        if not ids:
            return []
        placeholders = ",".join("?" for _ in ids)
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                f"SELECT * FROM message_attachments WHERE id IN ({placeholders})",
                ids,
            ).fetchall()
        by_id = {row["id"]: self._attachment_from_row(row) for row in rows}
        return [by_id[item] for item in ids if item in by_id]

    # ------------------------------------------------------------------
    # Image history
    # ------------------------------------------------------------------

    def add_image(self, record: ImageRecord) -> ImageRecord:
        data = record.model_dump(mode="json")
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO image_generations(
                    id, prompt, effective_prompt, negative_prompt, visual_type, aspect_ratio,
                    planner_used, model_profile, model_id, width, height, steps, guidance_scale,
                    seed, filename, image_url, created_at, device, regenerated_from
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    data["id"], data["prompt"], data["effective_prompt"], data["negative_prompt"],
                    data["visual_type"], data["aspect_ratio"], int(data["planner_used"]),
                    data["model_profile"], data["model_id"], data["width"], data["height"],
                    data["steps"], data["guidance_scale"], data["seed"], data["filename"],
                    data["image_url"], data["created_at"], data["device"], data["regenerated_from"],
                ),
            )
        return record

    def _image_from_row(self, row: sqlite3.Row) -> ImageRecord:
        return ImageRecord(
            id=row["id"],
            prompt=row["prompt"],
            effective_prompt=row["effective_prompt"],
            negative_prompt=row["negative_prompt"],
            visual_type=row["visual_type"],
            aspect_ratio=row["aspect_ratio"],
            planner_used=bool(row["planner_used"]),
            model_profile=row["model_profile"],
            model_id=row["model_id"],
            width=row["width"],
            height=row["height"],
            steps=row["steps"],
            guidance_scale=row["guidance_scale"],
            seed=row["seed"],
            filename=row["filename"],
            image_url=row["image_url"],
            created_at=text_to_dt(row["created_at"]),
            device=row["device"],
            regenerated_from=row["regenerated_from"],
        )

    def list_images(self, limit: int = 50) -> list[ImageRecord]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM image_generations ORDER BY created_at DESC LIMIT ?", (limit,)
            ).fetchall()
        return [self._image_from_row(row) for row in rows]

    def get_image(self, generation_id: str) -> ImageRecord | None:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM image_generations WHERE id = ?", (generation_id,)
            ).fetchone()
        return self._image_from_row(row) if row else None

    def delete_image(self, generation_id: str) -> ImageRecord | None:
        record = self.get_image(generation_id)
        if record is None:
            return None
        with self._lock, self._connect() as conn:
            conn.execute("DELETE FROM image_generations WHERE id = ?", (generation_id,))
        return record
