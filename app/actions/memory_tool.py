from app.database.repository import add_user_fact, delete_user_fact, get_session

def store_memory(fact: str) -> str:
    """
    Stores a permanent fact about the user in the SQLite database.
    """
    session = get_session()
    try:
        add_user_fact(session, fact)
        return f"Successfully stored memory: '{fact}' in the long-term database."
    except Exception as e:
        return f"Failed to store memory: {e}"
    finally:
        session.close()

def delete_memory(fact_id: int) -> str:
    """
    Deletes a permanent fact from the SQLite database using its ID.
    """
    session = get_session()
    try:
        success = delete_user_fact(session, fact_id)
        if success:
            return f"Successfully deleted memory ID: {fact_id}."
        else:
            return f"Failed to delete memory. ID: {fact_id} not found."
    except Exception as e:
        return f"Failed to delete memory: {e}"
    finally:
        session.close()
