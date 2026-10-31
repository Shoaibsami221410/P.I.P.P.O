from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from app.core.config import settings
from app.database.models import Base, Conversation, Message

# Setup Database Engine
engine = create_engine(settings.DATABASE_URL, connect_args={"check_same_thread": False})

# Create tables if they don't exist
Base.metadata.create_all(bind=engine)

SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

def get_session():
    return SessionLocal()

def create_conversation(session):
    conv = Conversation()
    session.add(conv)
    session.commit()
    session.refresh(conv)
    return conv

def get_conversation(session, conversation_id: int):
    return session.query(Conversation).filter(Conversation.id == conversation_id).first()

def add_message(session, conversation_id: int, role: str, content: str):
    msg = Message(conversation_id=conversation_id, role=role, content=content)
    session.add(msg)
    session.commit()
    session.refresh(msg)
    return msg

def get_messages(session, conversation_id: int):
    return session.query(Message).filter(Message.conversation_id == conversation_id).order_by(Message.created_at).all()

def add_user_fact(session, fact_text: str):
    from app.database.models import UserFact
    # Deduplication check
    existing = session.query(UserFact).filter(UserFact.fact == fact_text).first()
    if existing:
        return existing
        
    fact = UserFact(fact=fact_text)
    session.add(fact)
    session.commit()
    return fact

def get_all_facts(session):
    from app.database.models import UserFact
    return session.query(UserFact).order_by(UserFact.created_at).all()

def delete_user_fact(session, fact_id: int):
    from app.database.models import UserFact
    fact = session.query(UserFact).filter(UserFact.id == fact_id).first()
    if fact:
        session.delete(fact)
        session.commit()
        return True
    return False
