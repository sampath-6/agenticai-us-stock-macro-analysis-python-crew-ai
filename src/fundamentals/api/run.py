"""Start the API bound to loopback.  python -m src.fundamentals.api.run"""

import uvicorn

from ..config import settings
from ..logging_setup import setup_logging

if __name__ == "__main__":
    settings.require("jwt_secret", "auth_email")
    log_path = setup_logging()
    print(f"Logging to {log_path}")
    uvicorn.run(
        "src.fundamentals.api.main:app",
        host=settings.host,  # 127.0.0.1 — keep it that way
        port=settings.port,
        # Don't let uvicorn install its own logging config over ours; its
        # loggers then propagate to the root handlers set in setup_logging().
        log_config=None,
    )
