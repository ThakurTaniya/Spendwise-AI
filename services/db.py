"""SQLite storage for uploaded-document metadata and chat history."""
from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class Database:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.init()

    @contextmanager
    def conn(self):
        c = sqlite3.connect(self.path)
        c.row_factory = sqlite3.Row
        try:
            yield c
            c.commit()
        finally:
            c.close()

    def init(self):
        with self.conn() as c:
            c.executescript(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    id TEXT PRIMARY KEY, filename TEXT NOT NULL, stored_name TEXT NOT NULL,
                    size_bytes INTEGER, pages INTEGER, chunks INTEGER DEFAULT 0,
                    status TEXT NOT NULL, error TEXT, uploaded_at TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS chat_messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT NOT NULL,
                    role TEXT NOT NULL, content TEXT NOT NULL, sources TEXT, created_at TEXT NOT NULL);
                CREATE INDEX IF NOT EXISTS idx_chat_session ON chat_messages(session_id, id);
                """
            )

    # ----- documents -----
    def add_document(self, doc_id, filename, stored_name, size_bytes, pages):
        with self.conn() as c:
            c.execute("INSERT INTO documents (id, filename, stored_name, size_bytes, pages, status, uploaded_at) "
                      "VALUES (?,?,?,?,?,?,?)", (doc_id, filename, stored_name, size_bytes, pages, "processing", _now()))

    def update_document(self, doc_id, **fields):
        allowed = {"chunks", "status", "error", "pages"}
        fields = {k: v for k, v in fields.items() if k in allowed}
        if not fields:
            return
        sets = ", ".join(f"{k}=?" for k in fields)
        with self.conn() as c:
            c.execute(f"UPDATE documents SET {sets} WHERE id=?", (*fields.values(), doc_id))

    def list_documents(self, only_ready: bool = False):
        q = "SELECT * FROM documents" + (" WHERE status='ready'" if only_ready else "") + " ORDER BY uploaded_at DESC"
        with self.conn() as c:
            return [dict(r) for r in c.execute(q)]

    def get_document(self, doc_id):
        with self.conn() as c:
            r = c.execute("SELECT * FROM documents WHERE id=?", (doc_id,)).fetchone()
            return dict(r) if r else None

    def delete_document(self, doc_id):
        with self.conn() as c:
            c.execute("DELETE FROM documents WHERE id=?", (doc_id,))

    # ----- chat -----
    def add_message(self, session_id, role, content, sources=None):
        with self.conn() as c:
            c.execute("INSERT INTO chat_messages (session_id, role, content, sources, created_at) VALUES (?,?,?,?,?)",
                      (session_id, role, content, json.dumps(sources) if sources else None, _now()))

    def history(self, session_id, turns: int = 6):
        """Last `turns` user/assistant pairs, oldest first."""
        with self.conn() as c:
            rows = c.execute("SELECT role, content FROM chat_messages WHERE session_id=? ORDER BY id DESC LIMIT ?",
                             (session_id, turns * 2)).fetchall()
        return [dict(r) for r in reversed(rows)]

    def messages(self, session_id, limit: int = 60):
        with self.conn() as c:
            rows = c.execute("SELECT role, content, sources FROM chat_messages WHERE session_id=? ORDER BY id DESC LIMIT ?",
                             (session_id, limit)).fetchall()
        out = []
        for r in reversed(rows):
            out.append({"role": r["role"], "content": r["content"],
                        "sources": json.loads(r["sources"]) if r["sources"] else []})
        return out

    def clear_history(self, session_id):
        with self.conn() as c:
            c.execute("DELETE FROM chat_messages WHERE session_id=?", (session_id,))
