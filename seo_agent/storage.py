import os
from datetime import datetime
from sqlalchemy import create_engine, Column, Integer, String, Text, DateTime
from sqlalchemy.orm import declarative_base, sessionmaker
from dotenv import load_dotenv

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
        
        return [(row.session, str(row.created_at)) for row in query]
    finally:
        db.close()

def delete_session(session_id: str) -> None:
    db = SessionLocal()
    try:
        db.query(Conversation).filter(Conversation.session == session_id).delete()
        db.commit()
    finally:
        db.close()
