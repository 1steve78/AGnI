import hashlib
import os
import sqlite3
from datetime import datetime
from pathlib import Path
from sqlalchemy import create_engine, Column, Integer, String, Text, DateTime
from sqlalchemy.orm import declarative_base, sessionmaker
from dotenv import load_dotenv

# Local SQLite file used exclusively for the response cache
_CACHE_DB = Path(__file__).parent.parent / "response_cache.db"


def _cache_conn() -> sqlite3.Connection:
    """Return a sqlite3 connection to the local response-cache DB."""
    conn = sqlite3.connect(_CACHE_DB)
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS response_cache (
            query_hash TEXT PRIMARY KEY,
            query      TEXT,
            response   TEXT,
            tool_used  TEXT,
            created_at TEXT DEFAULT (datetime('now'))
        )
        """
    )
    conn.commit()
    return conn


def get_cached_response(query: str) -> str | None:
    """Return a previously cached LLM response, or None if not found."""
    query_hash = hashlib.md5(query.lower().strip().encode()).hexdigest()
    with _cache_conn() as conn:
        row = conn.execute(
            "SELECT response FROM response_cache WHERE query_hash = ?",
            (query_hash,),
        ).fetchone()
    return row[0] if row else None


def cache_response(query: str, response: str, tool_used: str = "") -> None:
    """Persist an LLM response so identical future queries are instant."""
    query_hash = hashlib.md5(query.lower().strip().encode()).hexdigest()
    with _cache_conn() as conn:
        conn.execute(
            """
            INSERT OR REPLACE INTO response_cache
                (query_hash, query, response, tool_used)
            VALUES (?, ?, ?, ?)
            """,
            (query_hash, query, response, tool_used),
        )
        conn.commit()

load_dotenv()

# Fallback to local sqlite if DATABASE_URL is missing or local path
db_url = os.environ.get("DATABASE_URL", "sqlite:///chat_memory.db")
engine = create_engine(db_url, echo=False)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()

class Conversation(Base):
    __tablename__ = "conversations"

    id = Column(Integer, primary_key=True, index=True)
    session = Column(String, index=True, nullable=False)
    role = Column(String, nullable=False)
    content = Column(Text, nullable=False)
    tool_used = Column(String, nullable=True)
    timestamp = Column(DateTime, default=datetime.utcnow)

def init_db() -> None:
    Base.metadata.create_all(bind=engine)

def save_message(session_id: str, role: str, content: str, tool_used: str | None = None) -> None:
    db = SessionLocal()
    try:
        new_conv = Conversation(
            session=session_id,
            role=role,
            content=content,
            tool_used=tool_used
        )
        db.add(new_conv)
        db.commit()
    finally:
        db.close()

def load_history(session_id: str, limit: int = 10) -> list[dict]:
    db = SessionLocal()
    try:
        rows = db.query(Conversation).filter(Conversation.session == session_id)\
                 .order_by(Conversation.id.desc()).limit(limit).all()
        # Reversed so chronological order
        return [
            {"role": row.role, "content": row.content, "tool_selected": row.tool_used}
            for row in reversed(rows)
        ]
    finally:
        db.close()

def get_all_sessions() -> list[tuple[str, str]]:
    db = SessionLocal()
    try:
        from sqlalchemy import func
        # Get unique sessions and their earliest timestamp
        query = db.query(
            Conversation.session, 
            func.min(Conversation.timestamp).label("created_at")
        ).group_by(Conversation.session).order_by(func.max(Conversation.id).desc()).all()
        
        result = []
        for row in query:
            # Get the first user message for preview
            first_msg = db.query(Conversation).filter(
                Conversation.session == row.session, 
                Conversation.role == "user"
            ).order_by(Conversation.id.asc()).first()
            
            content = first_msg.content if first_msg else "New Chat..."
            preview = (content[:22] + "…") if len(content) > 22 else content
            result.append((row.session, preview))
            
        return result
    finally:
        db.close()

def delete_session(session_id: str) -> None:
    db = SessionLocal()
    try:
        db.query(Conversation).filter(Conversation.session == session_id).delete()
        db.commit()
    finally:
        db.close()
