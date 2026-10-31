import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from app.database.models import Base
from app.memory.memory_manager import MemoryManager
from unittest.mock import patch

@pytest.fixture
def test_db_session():
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(bind=engine)
    Session = sessionmaker(bind=engine)
    session = Session()
    yield session
    session.close()

@patch("app.memory.memory_manager.get_session")
def test_memory_manager_flow(mock_get_session, test_db_session):
    mock_get_session.return_value = test_db_session
    
    manager = MemoryManager()
    
    # Start new conv
    conv_id = manager.start_new_conversation()
    assert conv_id is not None
    
    # Add messages
    manager.add_user_message("Hello Nova")
    manager.add_ai_message("Hi there!")
    
    # Get context
    context = manager.get_context(limit=5)
    
    assert len(context) == 2
    assert context[0]["role"] == "user"
    assert context[0]["content"] == "Hello Nova"
    assert context[1]["role"] == "assistant"
    assert context[1]["content"] == "Hi there!"
