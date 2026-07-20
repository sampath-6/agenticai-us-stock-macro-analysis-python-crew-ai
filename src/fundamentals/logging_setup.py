"""Application logging setup — the Python equivalent of a log4j config.

Python has no log4j (that is a Java library); the standard-library `logging`
module is its direct analog, with the same appender / layout / logger model.
`log4j appender`  -> `logging.Handler`
`log4j layout`    -> `logging.Formatter`
`log4j logger`    -> `logging.Logger`

setup_logging() wires a rotating file handler + a console handler onto the
root logger, so everything lands in one file regardless of who emitted it:
our own `fundamentals.*` loggers (including the Claude->Ollama fallback
ERROR/WARNING lines), uvicorn's access/error logs, and any library using the
stdlib logging module. Target file:

    logs/stock-macro-analysis-crewai.log   (rotated at 5 MB, 5 backups kept)

UTF-8 is forced on both handlers on purpose: CrewAI emits emoji, and the
Windows console codepage (cp1252) otherwise raises 'charmap' codec errors.

Note: CrewAI's verbose crew/agent boxes are written with print()/Rich, not
the logging module, so they appear on the console but not in this file. The
agent-level signal that *does* land here is what matters for the fallback:
which named agent's Claude call failed and which local model it switched to.
"""

from __future__ import annotations

import logging
import sys
from logging.handlers import RotatingFileHandler

from .config import settings

_CONFIGURED = False
_FMT = "%(asctime)s %(levelname)-7s %(name)s: %(message)s"
_DATEFMT = "%Y-%m-%d %H:%M:%S"
_MAX_BYTES = 5_000_000
_BACKUPS = 5


def setup_logging() -> str:
    """Configure root + uvicorn logging. Idempotent: safe to call from both
    entry points (run.py and, when launched via the uvicorn CLI, main.py)."""
    global _CONFIGURED

    settings.logs_dir.mkdir(parents=True, exist_ok=True)
    log_path = settings.logs_dir / settings.log_file_name
    if _CONFIGURED:
        return str(log_path)

    level = getattr(logging, settings.log_level.upper(), logging.INFO)
    formatter = logging.Formatter(_FMT, datefmt=_DATEFMT)

    file_handler = RotatingFileHandler(
        log_path, maxBytes=_MAX_BYTES, backupCount=_BACKUPS, encoding="utf-8"
    )
    file_handler.setFormatter(formatter)
    file_handler.setLevel(level)

    console = logging.StreamHandler(sys.stdout)
    console.setFormatter(formatter)
    console.setLevel(level)

    root = logging.getLogger()
    root.setLevel(level)
    # Drop handlers a prior call added, so re-running doesn't duplicate lines.
    for h in list(root.handlers):
        if getattr(h, "_fundamentals", False):
            root.removeHandler(h)
    file_handler._fundamentals = True  # type: ignore[attr-defined]
    console._fundamentals = True       # type: ignore[attr-defined]
    root.addHandler(file_handler)
    root.addHandler(console)

    # uvicorn installs its own handlers on these loggers (and sets
    # propagate=False on some). Strip those and let the records bubble up to
    # the root handlers above instead, so every uvicorn line is written to the
    # console and the file exactly once — no duplicates, one uniform format.
    for name in ("uvicorn", "uvicorn.error", "uvicorn.access"):
        lg = logging.getLogger(name)
        lg.handlers.clear()
        lg.propagate = True

    _CONFIGURED = True
    logging.getLogger("fundamentals").info("Logging initialized -> %s", log_path)
    return str(log_path)
