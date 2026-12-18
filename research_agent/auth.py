"""Who may use the app: a password for the web page, a key for the API.

Both come from the environment (or app secrets), never from code. Unset means no check,
which is fine on your own computer but not for a public app.
"""

import hmac
import logging

from research_agent import config
from research_agent.guardrails import RateLimiter

logger = logging.getLogger(__name__)

# Shared by all visitors: someone guessing can't get more tries by opening new tabs.
_failures = RateLimiter(limit=5, window=60)


def _matches(given: str, expected: str) -> bool:
    # compare_digest takes the same time however many characters match, so timing reveals nothing.
    return hmac.compare_digest(given.encode(), expected.encode())


def check_password(given: str) -> tuple[bool, str]:
    """(ok, message). Refuses every attempt for a while after too many wrong ones."""
    wait = _failures.wait_seconds()
    if wait:
        return False, f"Too many wrong passwords. Try again in {wait} seconds."
    if config.APP_PASSWORD and _matches(given, config.APP_PASSWORD):
        return True, ""
    _failures.record()
    logger.warning("login failed")
    return False, "Wrong password."


def check_api_key(given: str | None) -> bool:
    return not config.API_KEY or _matches(given or "", config.API_KEY)
