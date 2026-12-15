"""Bounded retries for the synchronous Groq calls used by serving and evaluation."""
import logging
import math
import random
import time
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime

from groq import APIConnectionError, APIStatusError
from langchain_groq import ChatGroq

logger = logging.getLogger(__name__)
MAX_ATTEMPTS = 3
MAX_RETRY_DELAY = 5.0


def daily_quota_error(exc):
    message = str(exc).lower()
    return getattr(exc, "status_code", None) == 429 and any(
        marker in message for marker in ("tokens per day", "requests per day", "daily quota", "tpd", "rpd")
    )


def retry_after(exc):
    """Parse provider retry hints in seconds or HTTP-date format."""
    response = getattr(exc, "response", None)
    if response is None:
        return None
    value = response.headers.get("retry-after")
    if not value:
        return None
    try:
        seconds = float(value)
    except ValueError:
        try:
            seconds = (parsedate_to_datetime(value) - datetime.now(timezone.utc)).total_seconds()
        except (ValueError, TypeError, OverflowError):
            return None
    return max(0, seconds) if math.isfinite(seconds) else None


class ReliableChatGroq(ChatGroq):
    def invoke(self, input, config=None, *, stop=None, **kwargs):
        for attempt in range(1, MAX_ATTEMPTS + 1):
            try:
                return super().invoke(input, config=config, stop=stop, **kwargs)
            except (APIConnectionError, APIStatusError) as exc:
                status = getattr(exc, "status_code", None)
                transient = isinstance(exc, APIConnectionError) or status in (408, 429, 500, 502, 503, 504)
                if not transient or daily_quota_error(exc) or attempt == MAX_ATTEMPTS:
                    raise
                minimum = retry_after(exc) or 0
                if minimum > MAX_RETRY_DELAY:
                    raise
                backoff = 0.5 * 2 ** (attempt - 1)
                delay = max(minimum, random.uniform(backoff / 2, backoff))
                logger.warning("Groq %s on attempt %d, retrying in %.2fs", status or type(exc).__name__,
                               attempt, delay)
                time.sleep(delay)
