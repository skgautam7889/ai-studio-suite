from pathlib import Path

from app.database import Database


def test_attachment_is_linked_to_user_message(tmp_path: Path):
    db = Database(tmp_path / "studio.db")
    conversation = db.create_conversation(title="Vision chat")
    attachment = db.create_attachment(
        original_name="screen.png",
        stored_name="stored.png",
        mime_type="image/png",
        size_bytes=123,
        url="/uploads/chat/stored.png",
    )

    message = db.add_message(
        conversation.id,
        role="user",
        content="Explain this screenshot",
        attachment_ids=[attachment.id],
    )

    assert len(message.attachments) == 1
    loaded = db.get_conversation(conversation.id)
    assert loaded is not None
    assert loaded.messages[0].attachments[0].original_name == "screen.png"


def test_conversation_rename(tmp_path: Path):
    db = Database(tmp_path / "studio.db")
    conversation = db.create_conversation(title="Old title")
    updated = db.update_conversation(conversation.id, title="New title")
    assert updated is not None
    assert updated.title == "New title"
