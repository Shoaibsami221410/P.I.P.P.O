import ctypes
import time
from app.core.logging import logger

def lock_workstation() -> str:
    """
    Physically locks the Windows workstation, kicking the user to the login screen.
    """
    logger.info("Executing Intruder Lockdown! Locking Windows workstation...")
    try:
        # Give Pippo 2 seconds to finish speaking his warning before the screen goes black
        time.sleep(2)
        ctypes.windll.user32.LockWorkStation()
        return "SUCCESS: Workstation is now locked."
    except Exception as e:
        logger.error(f"Failed to lock workstation: {e}")
        return f"ERROR: Failed to lock workstation - {e}"
