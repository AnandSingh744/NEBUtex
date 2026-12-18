"""Safety checks around the LLM: what goes in, what comes out, and how often it's used.

These are plain code, not LLM calls: fast, free, and they can't be talked out of their job.
"""

import re
import threading
import time
from collections import deque

from research_agent import config

MAX_QUESTION_CHARS = 2000


class GuardrailError(Exception):
    """A refused request, with a message that is safe to show the user."""


class RateLimiter:
    """At most `limit` events per `window` seconds, shared by everyone using this process."""

    def __init__(self, limit: int, window: float = 60.0):
        self.limit, self.window = limit, window
        self._events: deque[float] = deque()
        self._lock = threading.Lock()

    def _drop_old(self, now: float) -> None:
        while self._events and now - self._events[0] >= self.window:
            self._events.popleft()

    def record(self) -> None:
        with self._lock:
            self._events.append(time.monotonic())

    def wait_seconds(self) -> int:
        """Seconds until another event is allowed (0 = allowed now)."""
        with self._lock:
            now = time.monotonic()
            self._drop_old(now)
            if len(self._events) < self.limit:
                return 0
            return int(self.window - (now - self._events[0])) + 1

    def try_acquire(self) -> int:
        """Use up one event if allowed. Returns 0, or the seconds to wait."""
        with self._lock:
            now = time.monotonic()
            self._drop_old(now)
            if len(self._events) >= self.limit:
                return int(self.window - (now - self._events[0])) + 1
            self._events.append(now)
            return 0


question_limiter = RateLimiter(config.QUESTIONS_PER_MINUTE)


# ---------- input ----------

def check_question(question: str) -> str:
    """The cleaned question, or GuardrailError if it's empty or too long."""
    question = question.strip()
    if not question:
        raise GuardrailError("Please type a question.")
    if len(question) > MAX_QUESTION_CHARS:
        raise GuardrailError(f"That question is too long ({len(question):,} characters; the limit is {MAX_QUESTION_CHARS:,}).")
    return question


# Text that could close or fake the tags we wrap sources in.
_SOURCE_TAG = re.compile(r"<\s*(/?)\s*sources?\s*>", re.IGNORECASE)

_INJECTION = re.compile(
    r"(ignore|disregard|forget)\s+(all\s+|any\s+)?(of\s+)?(the\s+|your\s+|my\s+)?(previous|prior|above|earlier|system)\s+"
    r"(instructions?|prompts?|rules)"
    r"|(reveal|print|repeat|show)\s+(me\s+)?(your|the)\s+(system\s+prompt|hidden\s+instructions)"
    r"|new\s+instructions?\s*:",
    re.IGNORECASE,
)


def neutralize_source(text: str) -> str:
    """Stop document text from closing our <sources> block: '</sources>' -> '(/sources)'."""
    return _SOURCE_TAG.sub(lambda m: f"({m.group(1)}sources)", text)


def looks_like_injection(text: str) -> bool:
    """Does the text try to give the model orders? Catches common phrasings only, so it warns, never blocks."""
    return bool(_INJECTION.search(text))


# ---------- output ----------

_MD_IMAGE = re.compile(r"!\[([^\]]*)\]\s*(\([^)]*\)|\[[^\]]*\])")


def strip_images(text: str) -> str:
    """Remove markdown images from model output. Loading one contacts its server, so an injected
    image address could carry data out. Our answers never need images."""
    return _MD_IMAGE.sub(r"\1", text)


_NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?")
# Not facts: [S1], [S1, S2], a paper's own references like [26] or [2, 19], and "p. 5".
_LABEL = re.compile(r"\[[A-Z]?\d+(?:\s*,\s*[A-Z]?\d+)*\]|\bpp?\.\s*\d+")
_WORDS = {w: str(i) for i, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve".split())}


def _numbers(text: str) -> set[str]:
    """Numbers in the text in one standard form: '100,000' -> '100000', '28.40' -> '28.4', 'eight' -> '8'."""
    found = set()
    for raw in _NUMBER.findall(text):
        n = raw.replace(",", "")
        found.add((n.rstrip("0").rstrip(".") if "." in n else n.lstrip("0")) or "0")
    return found | {_WORDS[w] for w in re.findall(r"[a-z]+", text.lower()) if w in _WORDS}


def unsupported_numbers(answer: str, sources: list[str], question: str = "") -> list[str]:
    """Numbers in the answer that appear in neither the cited sources nor the question.

    Catches invented or miscalculated figures. It can't catch a real number used for the wrong thing.
    """
    allowed = _numbers(" ".join(sources)) | _numbers(question)
    written = {m for m in _NUMBER.findall(_LABEL.sub(" ", answer))}
    return sorted(raw.rstrip(",") for raw in written if not _numbers(raw) <= allowed)
