"""Check that everything the app needs is set up, and say how to fix what isn't.

Usage:
    python -m research_agent.doctor            # exit code 1 if something is broken
"""

import sys

from research_agent import config
from research_agent.db import DatabaseError
from research_agent.embedder import embed_query
from research_agent.llm_client import check_llm
from research_agent.store import get_store


def run_checks() -> list[tuple[str, str, str]]:
    """(level, name, detail) for each check; level is ok, warn or fail."""
    results = []
    hosted = config.LLM_PROVIDER != "ollama"

    ok, why = check_llm()
    results.append(("ok" if ok else "fail", "Language model", config.MODEL if ok else why))

    size = len(embed_query("test"))
    results.append(("ok", "Embedding model", config.EMBEDDING_MODEL) if size == config.EMBEDDING_DIM else
                   ("fail", "Embedding model", f"gives {size} numbers but EMBEDDING_DIM is {config.EMBEDDING_DIM}"))

    if not config.DATABASE_URL:
        results.append(("warn", "Database", "DATABASE_URL is not set: documents stay on this computer and chats aren't saved"))
    try:
        store = get_store()
        documents, passages = len(store.list_documents()), store.count()
        results.append(("ok" if passages else "warn", "Library",
                        f"{documents} documents, {passages} passages ({type(store).__name__})"))
    except DatabaseError as e:
        results.append(("fail", "Database", str(e)))

    for name, value, effect in (("APP_PASSWORD", config.APP_PASSWORD, "anyone with the link can use the web app"),
                                ("API_KEY", config.API_KEY, "anyone who can reach the API can use it")):
        if value:
            weak = len(value) < 12
            results.append(("warn" if weak else "ok", name, "shorter than 12 characters" if weak else "set"))
        else:
            results.append(("warn" if hosted else "ok", name, f"not set: {effect}" if hosted else "not set (fine on your own computer)"))
    return results


if __name__ == "__main__":
    checks = run_checks()
    for level, name, detail in checks:
        print(f"{ {'ok': '✅', 'warn': '⚠️ ', 'fail': '❌'}[level]} {name:16} {detail}")
    sys.exit(any(level == "fail" for level, *_ in checks))
