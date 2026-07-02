"""Short-term (in-session) and long-term (SQLite + embeddings) memory."""
import io
import sqlite3
from pathlib import Path

import numpy as np

DB_PATH = Path.home() / ".agentix" / "memory.db"

_SCHEMA = """
CREATE TABLE IF NOT EXISTS memories (
  id INTEGER PRIMARY KEY,
  content TEXT NOT NULL,
  embedding BLOB NOT NULL,
  created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
  session_id TEXT
);
"""


def _serialize(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    np.save(buf, arr)
    return buf.getvalue()


def _deserialize(blob: bytes) -> np.ndarray:
    # allow_pickle=False: a tampered DB blob must not be able to execute code on load.
    return np.load(io.BytesIO(blob), allow_pickle=False)


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    if denom == 0:
        return 0.0
    return float(np.dot(a, b) / denom)


class ShortTermMemory:
    """Rolling window of the last N messages in the current session."""

    def __init__(self, window: int = 20):
        self.window = window
        self.messages: list[dict] = []

    def add(self, role: str, content: str) -> None:
        self.messages.append({"role": role, "content": content})
        if len(self.messages) > self.window:
            self.messages = self.messages[-self.window :]

    def get(self) -> list[dict]:
        return list(self.messages)


class LongTermMemory:
    """Persistent fact store with cosine-similarity retrieval over embeddings."""

    def __init__(self, db_path: Path | str = DB_PATH):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(self.db_path))
        self.conn.executescript(_SCHEMA)
        self.conn.commit()

    def store(self, content: str, embedding: np.ndarray, session_id: str | None = None) -> None:
        self.conn.execute(
            "INSERT INTO memories (content, embedding, session_id) VALUES (?, ?, ?)",
            (content, _serialize(embedding), session_id),
        )
        self.conn.commit()

    def retrieve(self, query_embedding: np.ndarray, top_k: int = 3) -> list[str]:
        rows = self.conn.execute("SELECT content, embedding FROM memories").fetchall()
        scored = [
            (cosine_similarity(query_embedding, _deserialize(blob)), content)
            for content, blob in rows
        ]
        scored.sort(key=lambda x: x[0], reverse=True)
        return [content for _, content in scored[:top_k]]

    def list_all(self) -> list[tuple]:
        return self.conn.execute(
            "SELECT id, content, created_at FROM memories ORDER BY created_at DESC"
        ).fetchall()

    def clear(self) -> None:
        self.conn.execute("DELETE FROM memories")
        self.conn.commit()

    def close(self) -> None:
        self.conn.close()
