"""
Sportmonks API v3 HTTP client with token-bucket rate limiting and retry logic.

Rate limit: handled client-side to avoid 429s.
Retry: exponential backoff via tenacity.
"""

import time
import threading
from typing import Any

import httpx
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type

from config import SPORTMONKS_TOKEN, SPORTMONKS_BASE_URL, SPORTMONKS_RATE_LIMIT


class TokenBucket:
    """Thread-safe token bucket for rate limiting."""

    def __init__(self, rate: float, capacity: float):
        self._rate = rate          # tokens per second
        self._capacity = capacity
        self._tokens = capacity
        self._last_refill = time.monotonic()
        self._lock = threading.Lock()

    def consume(self, tokens: float = 1.0) -> None:
        with self._lock:
            now = time.monotonic()
            elapsed = now - self._last_refill
            self._tokens = min(self._capacity, self._tokens + elapsed * self._rate)
            self._last_refill = now

            if self._tokens < tokens:
                wait = (tokens - self._tokens) / self._rate
                time.sleep(wait)
                self._tokens = 0
            else:
                self._tokens -= tokens


_bucket = TokenBucket(rate=SPORTMONKS_RATE_LIMIT / 60.0, capacity=10.0)


class SportmonksClient:
    def __init__(self, token: str = SPORTMONKS_TOKEN, timeout: float = 30.0):
        if not token:
            raise ValueError("SPORTMONKS_API_TOKEN not set in .env")
        self._token = token
        self._base = SPORTMONKS_BASE_URL
        self._client = httpx.Client(
            timeout=timeout,
            headers={"Accept": "application/json"},
        )

    @retry(
        stop=stop_after_attempt(4),
        wait=wait_exponential(multiplier=1, min=1, max=30),
        retry=retry_if_exception_type((httpx.HTTPStatusError, httpx.TimeoutException)),
        reraise=True,
    )
    def _get(self, path: str, params: dict | None = None) -> dict:
        _bucket.consume()
        p = params or {}
        p["api_token"] = self._token
        resp = self._client.get(f"{self._base}/{path.lstrip('/')}", params=p)
        if resp.status_code == 429:
            retry_after = int(resp.headers.get("Retry-After", 60))
            time.sleep(retry_after)
            resp.raise_for_status()
        resp.raise_for_status()
        return resp.json()

    def paginate(self, path: str, params: dict | None = None) -> list[dict]:
        """Fetch all pages of a paginated endpoint."""
        results = []
        p = dict(params or {})
        page = 1
        while True:
            p["page"] = page
            data = self._get(path, p)
            items = data.get("data", [])
            if not items:
                break
            results.extend(items if isinstance(items, list) else [items])
            meta = data.get("pagination") or data.get("meta", {})
            if not meta or page >= meta.get("last_page", 1):
                break
            page += 1
        return results

    def close(self):
        self._client.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
