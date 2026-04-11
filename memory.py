import sqlite3
from pathlib import Path


DB_PATH = Path("chat_memory.db")


def init_db() -> None:
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS conversations (
                id        INTEGER PRIMARY KEY AUTOINCREMENT,
                session   TEXT NOT NULL,
                role      TEXT NOT NULL,
                content   TEXT NOT NULL,
                tool_used TEXT,
                timestamp TEXT DEFAULT (datetime('now'))
            )
            """
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_conversations_session ON conversations (session, id)"
        )


def save_message(
    session_id: str, role: str, content: str, tool_used: str | None = None
) -> None:
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """
            INSERT INTO conversations (session, role, content, tool_used)
            VALUES (?, ?, ?, ?)
            """,
            (session_id, role, content, tool_used),
        )


def load_history(session_id: str, limit: int = 10) -> list[dict]:
    with sqlite3.connect(DB_PATH) as conn:
        rows = conn.execute(
            """
            SELECT role, content, tool_used
            FROM conversations
            WHERE session = ?
            ORDER BY id DESC
            LIMIT ?
            """,
            (session_id, limit),
        ).fetchall()

    return [
        {"role": role, "content": content, "tool_selected": tool_used}
        for role, content, tool_used in reversed(rows)
    ]


def get_all_sessions() -> list[tuple[str, str]]:
    with sqlite3.connect(DB_PATH) as conn:
        return conn.execute(
            """
            SELECT session, MIN(timestamp) AS created_at
            FROM conversations
            GROUP BY session
            ORDER BY MAX(id) DESC
            """
        ).fetchall()


def delete_session(session_id: str) -> None:
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("DELETE FROM conversations WHERE session = ?", (session_id,))
