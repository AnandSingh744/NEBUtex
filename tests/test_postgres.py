"""The real SQL against a real PostgreSQL. Runs only with TEST_DATABASE_URL (a throwaway database; CI sets it)."""

import logging
import os

import numpy as np
import pytest

from research_agent import config, db, monitoring
from research_agent.chat_store import ChatStore
from research_agent.chunker import Chunk
from research_agent.observability import log_event, new_request_id
from research_agent.pg_store import PostgresStore

URL = os.getenv("TEST_DATABASE_URL")
pytestmark = pytest.mark.skipif(not URL, reason="TEST_DATABASE_URL is not set")


@pytest.fixture(scope="module", autouse=True)
def database():
    previous, config.DATABASE_URL = config.DATABASE_URL, URL
    db.get_pool()
    yield
    monitoring.flush()
    db._pool.close()
    db._pool, config.DATABASE_URL = None, previous


def document(name, texts):
    chunks = [Chunk(f"{name}:p1:c{i}", name, 1, t) for i, t in enumerate(texts)]
    return chunks, np.eye(len(texts), config.EMBEDDING_DIM, dtype=np.float32)


def save(store, name, texts):
    chunks, vectors = document(name, texts)
    store.save_document(name, "hash", 1, {"chunk_size": 1}, chunks, vectors)


def test_migrations_are_applied_once():
    assert db.init_db() == []


def test_documents_search_replace_delete():
    store = PostgresStore()
    save(store, "a.pdf", ["attention heads", "zebra stripes\x00", "label smoothing"])
    save(store, "b.pdf", ["zebra crossing"])
    query = np.eye(1, config.EMBEDDING_DIM, 1, dtype=np.float32)[0]

    best, score = store.search(query, 1)[0]
    assert best.text == "zebra stripes" and score == pytest.approx(1.0)  # NUL removed, right chunk first
    assert {c.source for c, _ in store.search(query, 5, source="b.pdf")} == {"b.pdf"}
    assert {c.source for c, _ in store.keyword_search("which zebras are there?", 5)} == {"a.pdf", "b.pdf"}
    assert [c.text for c in store.document_chunks("a.pdf")][0] == "attention heads"

    save(store, "a.pdf", ["new version"])
    assert store.count("a.pdf") == 1 and store.get_document("a.pdf")["num_chunks"] == 1
    assert store.delete_document("a.pdf") and store.delete_document("b.pdf") and store.count() == 0


def test_failed_save_keeps_the_old_version():
    store = PostgresStore()
    save(store, "a.pdf", ["old"])
    chunks, vectors = document("a.pdf", ["x", "y"])
    chunks[1].chunk_id = chunks[0].chunk_id  # duplicate key: fails half-way through
    with pytest.raises(Exception):
        store.save_document("a.pdf", "new", 1, {}, chunks, vectors)
    assert [c.text for c in store.document_chunks("a.pdf")] == ["old"]
    store.delete_document("a.pdf")


def test_conversations():
    chats = ChatStore()
    cid = chats.create_conversation("How many heads?")
    chats.add_message(cid, "user", "How many heads?")
    chats.add_message(cid, "assistant", "8 [S1].", "answered", [{"label": "S1"}])
    assert [m["content"] for m in chats.get_messages(cid)] == ["How many heads?", "8 [S1]."]
    chats.delete_conversation(cid)
    assert chats.get_messages(cid) == []


def test_monitoring_saves_events_without_user_text(monkeypatch):
    monkeypatch.setattr(monitoring, "BATCH_SECONDS", 0.1)
    logger = logging.getLogger("research_agent.rag")
    logger.setLevel(logging.INFO)
    monitoring.start()
    request_id = new_request_id()
    log_event(logger, "llm call", ok=True, ms=1500, input_tokens=100, output_tokens=20)
    log_event(logger, "answer", status="answered")
    try:
        raise ValueError("private question text")
    except ValueError:
        logger.exception("unhandled error")
    monitoring.flush()

    result = monitoring.summary()
    assert result["steps"] == [{"step": "llm call", "count": 1, "failed": 0, "typical_s": 1.5, "slow_5pct_s": 1.5}]
    assert result["answers"] == {"answered": 1} and result["input_tokens"] == 100
    assert [(f["request"], f["error"]) for f in result["failures"]] == [(request_id, "ValueError")]
    assert "private" not in str(result)
