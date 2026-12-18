"""Structured logging: one JSON line per event, linked by a request id.

Questions, answers and document text are never logged, only sizes, timings and outcomes.
"""

import json
import logging
import os
import time
import uuid
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timezone

# The id of the request being handled. A ContextVar keeps a separate value per request/thread.
_request_id: ContextVar[str] = ContextVar("request_id", default="-")


def new_request_id() -> str:
    """Start a new request: every log line from here on (in this context) carries this id."""
    request_id = uuid.uuid4().hex[:8]
    _request_id.set(request_id)
    return request_id


def get_request_id() -> str:
    return _request_id.get()


def keep_request_id(fn):
    """Wrap a function for a thread pool: new threads don't inherit the request id by themselves."""
    request_id = get_request_id()

    def wrapped(*args, **kwargs):
        _request_id.set(request_id)
        return fn(*args, **kwargs)
    return wrapped


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        entry = {
            "time": datetime.fromtimestamp(record.created, timezone.utc).isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "request": get_request_id(),
            "logger": record.name,
            "event": record.getMessage(),
            **getattr(record, "fields", {}),
        }
        if record.exc_info:
            entry["traceback"] = self.formatException(record.exc_info)
        return json.dumps(entry, ensure_ascii=False, default=str)


def setup_logging() -> None:
    """Send the app's logs to the terminal as JSON lines. Safe to call more than once."""
    root = logging.getLogger()
    if any(isinstance(h.formatter, JsonFormatter) for h in root.handlers):
        return
    handler = logging.StreamHandler()
    handler.setFormatter(JsonFormatter())
    root.addHandler(handler)
    root.setLevel(os.getenv("LOG_LEVEL", "INFO").upper())
    for noisy in ("httpx", "httpx2", "httpcore", "openai", "urllib3", "watchdog"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def log_event(logger: logging.Logger, event: str, **fields) -> None:
    logger.info(event, extra={"fields": fields})


@contextmanager
def timed(logger: logging.Logger, event: str, **fields):
    """Log how long a step took and whether it worked. Yields a dict for adding more fields."""
    start = time.perf_counter()
    try:
        yield fields
    except Exception as e:
        logger.warning(event, extra={"fields": {
            **fields, "ok": False, "error": type(e).__name__, "ms": round((time.perf_counter() - start) * 1000)}})
        raise
    log_event(logger, event, **fields, ok=True, ms=round((time.perf_counter() - start) * 1000))
