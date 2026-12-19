"""Rate-limited, retrying Deribit public API client (one process-wide limiter, 5 req/s)."""

import threading
import time

import requests

MAIN = "https://www.deribit.com/api/v2/public"
HISTORY = "https://history.deribit.com/api/v2/public"

MAX_TRIES = 8
MAX_BACKOFF = 32.0
MIN_INTERVAL = 0.2  # 5 requests/second across all currencies
TIMEOUT = 60
_RATE_LIMIT_CODES = {10028}

_lock = threading.Lock()
_next_at = 0.0


class DeribitError(RuntimeError):
    """A non-retriable error returned by the API."""

    def __init__(self, method: str, error: dict):
        super().__init__(f"{method}: {error}")
        self.error = error


def _throttle() -> None:
    global _next_at
    with _lock:
        now = time.monotonic()
        wait = _next_at - now
        _next_at = max(now, _next_at) + MIN_INTERVAL
    if wait > 0:
        time.sleep(wait)


def get(base: str, method: str, **params):
    """GET ``base/method`` and return ``result``; retry 429/5xx/connection errors with backoff 1..32 s."""
    params = {k: v for k, v in params.items() if v is not None}
    last = "no attempt"
    for attempt in range(MAX_TRIES):
        _throttle()
        try:
            resp = requests.get(f"{base}/{method}", params=params, timeout=TIMEOUT)
            status = resp.status_code
            if status == 429 or status >= 500:
                last = f"HTTP {status}"
            else:
                body = resp.json()
                err = body.get("error")
                if err is None:
                    return body["result"]
                if err.get("code") not in _RATE_LIMIT_CODES:
                    raise DeribitError(method, err)
                last = f"api error {err.get('code')}"
        except (requests.ConnectionError, requests.Timeout) as exc:
            last = f"{type(exc).__name__}"
        if attempt < MAX_TRIES - 1:
            time.sleep(min(2.0**attempt, MAX_BACKOFF))
    raise RuntimeError(f"{method} failed after {MAX_TRIES} tries ({last})")
