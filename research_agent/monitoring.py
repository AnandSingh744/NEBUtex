"""Keep key log events in the database for 30 days, so they survive restarts of the cloud app.

A logging handler picks out the events worth keeping and a background thread writes them in
batches, so saving never slows an answer down. Like the logs, they hold timings, sizes and
outcomes only: no questions, answers or document text.
"""

import atexit
import logging
import queue
import threading
import time

from psycopg.types.json import Jsonb

from research_agent.db import DatabaseError, connection
from research_agent.observability import get_request_id

KEEP_EVENTS = {"answer", "retrieval", "llm call"}
KEEP_DAYS = 30
BATCH_SECONDS = 2

_queue: queue.Queue = queue.Queue(maxsize=1000)
_start_lock = threading.Lock()
_started = False


class _EventHandler(logging.Handler):
    def emit(self, record: logging.LogRecord) -> None:
        if record.name == "research_agent.db":
            return  # about the database itself: saving it there would fail too, in a loop
        event = record.getMessage()
        if event not in KEEP_EVENTS and record.levelno < logging.ERROR:
            return
        fields = dict(getattr(record, "fields", {}))
        if record.exc_info and record.exc_info[0]:
            fields["error"] = record.exc_info[0].__name__  # the type only: messages can contain user text
        ok = fields.pop("ok", record.levelno < logging.ERROR)
        try:
            _queue.put_nowait((get_request_id(), event, ok, fields.pop("ms", None), Jsonb(fields)))
        except queue.Full:
            pass  # losing a statistic is better than slowing the app down


def _write_forever() -> None:
    cleaned = False
    while True:
        batch = [_queue.get()]
        time.sleep(BATCH_SECONDS)  # let a few more events arrive
        while not _queue.empty() and len(batch) < 100:
            batch.append(_queue.get())
        try:
            with connection() as conn, conn.cursor() as cur:
                cur.executemany("INSERT INTO usage_events (request_id, event, ok, ms, fields) VALUES (%s, %s, %s, %s, %s)", batch)
                if not cleaned:
                    cur.execute("DELETE FROM usage_events WHERE at < now() - make_interval(days => %s)", (KEEP_DAYS,))
                    cleaned = True
        except DatabaseError:
            pass  # already logged by db.py; drop this batch and carry on
        finally:
            for _ in batch:
                _queue.task_done()


def start() -> None:
    """Begin saving events (needs a database). Safe to call more than once."""
    global _started
    with _start_lock:
        if _started:
            return
        logging.getLogger().addHandler(_EventHandler())
        threading.Thread(target=_write_forever, name="monitoring", daemon=True).start()
        atexit.register(flush)
        _started = True


def flush(timeout: float = 5.0) -> None:
    """Wait (briefly) until queued events are written."""
    deadline = time.monotonic() + timeout
    while _queue.unfinished_tasks and time.monotonic() < deadline:
        time.sleep(0.05)


def summary(hours: int = 24) -> dict:
    """Totals for the Monitor page."""
    since = "at > now() - make_interval(hours => %s)"
    with connection() as conn:
        steps = conn.execute(f"""
            SELECT event, count(*), count(*) FILTER (WHERE NOT ok),
                   percentile_cont(0.5) WITHIN GROUP (ORDER BY ms), percentile_cont(0.95) WITHIN GROUP (ORDER BY ms)
            FROM usage_events WHERE {since} AND ms IS NOT NULL GROUP BY event ORDER BY event""", (hours,)).fetchall()
        answers = conn.execute(f"""
            SELECT fields->>'status', count(*) FROM usage_events
            WHERE {since} AND event = 'answer' GROUP BY 1 ORDER BY 2 DESC""", (hours,)).fetchall()
        tokens = conn.execute(f"""
            SELECT coalesce(sum((fields->>'input_tokens')::bigint), 0), coalesce(sum((fields->>'output_tokens')::bigint), 0)
            FROM usage_events WHERE {since} AND event = 'llm call'""", (hours,)).fetchone()
        failures = conn.execute(f"""
            SELECT at, request_id, event, fields->>'error' FROM usage_events
            WHERE {since} AND NOT ok ORDER BY at DESC LIMIT 20""", (hours,)).fetchall()
    return {
        "steps": [{"step": r[0], "count": r[1], "failed": r[2], "typical_s": round(r[3] / 1000, 1), "slow_5pct_s": round(r[4] / 1000, 1)}
                  for r in steps],
        "answers": {r[0]: r[1] for r in answers},
        "input_tokens": int(tokens[0]), "output_tokens": int(tokens[1]),
        "failures": [{"time": r[0], "request": r[1], "step": r[2], "error": r[3]} for r in failures],
    }
