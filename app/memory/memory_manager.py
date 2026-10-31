from app.database.repository import get_session, create_conversation, get_conversation, add_message, get_messages

class MemoryManager:
    def __init__(self):
        self.current_conversation_id = None
        
        # Auto-resume the most recent conversation
        from app.database.models import Conversation
        session = get_session()
        try:
            latest_conv = session.query(Conversation).order_by(Conversation.created_at.desc()).first()
            if latest_conv:
                self.current_conversation_id = latest_conv.id
        finally:
            session.close()
            
    def start_new_conversation(self):
        session = get_session()
        try:
            conv = create_conversation(session)
            self.current_conversation_id = conv.id
            return conv.id
        finally:
            session.close()

    def load_conversation(self, conversation_id: int):
        session = get_session()
        try:
            conv = get_conversation(session, conversation_id)
            if conv:
                self.current_conversation_id = conv.id
                return True
            return False
        finally:
            session.close()

    def add_user_message(self, content: str):
        if not self.current_conversation_id:
            self.start_new_conversation()
        session = get_session()
        try:
            add_message(session, self.current_conversation_id, "user", content)
        finally:
            session.close()

    def add_ai_message(self, content: str):
        if not self.current_conversation_id:
            self.start_new_conversation()
        session = get_session()
        try:
            add_message(session, self.current_conversation_id, "assistant", content)
        finally:
            session.close()

    def get_context(self, limit: int = 10):
        if not self.current_conversation_id:
            return []
        
        session = get_session()
        try:
            # Get the last 'limit' messages for context
            messages = get_messages(session, self.current_conversation_id)
            context = [{"role": msg.role, "content": msg.content} for msg in messages[-limit:]]
            return context
        finally:
            session.close()

    def get_long_term_memory(self) -> str:
        from app.database.repository import get_all_facts
        session = get_session()
        try:
            facts = get_all_facts(session)
            if not facts:
                return ""
            
            memory_str = "LONG TERM MEMORY (Core facts you must remember about the user):\n"
            for f in facts:
                memory_str += f"[ID: {f.id}] {f.fact}\n"
            return memory_str
        finally:
            session.close()
