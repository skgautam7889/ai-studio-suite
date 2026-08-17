from pathlib import Path

from app.database import Database


def test_conversation_round_trip(tmp_path: Path):
    db = Database(tmp_path / "studio.db")
    conversation = db.create_conversation(title="Test chat", model="model-a", system_prompt="System")
    db.add_message(conversation.id, role="user", content="Hello")
    db.add_message(conversation.id, role="assistant", content="Hi")

    loaded = db.get_conversation(conversation.id)
    assert loaded is not None
    assert loaded.title == "Test chat"
    assert [item.content for item in loaded.messages] == ["Hello", "Hi"]
