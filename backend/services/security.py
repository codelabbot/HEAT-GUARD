"""API key authentication, sliding-window rate limiter, and structured logging.

SECURITY (Rule 5): Zero hardcoded secrets or API keys anywhere in code.
Keys are loaded strictly from environment variables (`HEATGUARD_API_KEYS` or
`HEATGUARD_API_KEY`) or injected explicitly by tests/callers.
"""

from __future__ import annotations

import hmac
import logging
import os
import threading
import time
from collections import deque
from dataclasses import dataclass

logger = logging.getLogger("heatguard.api")


def load_api_keys_from_env() -> frozenset[str]:
    """Load allowed API keys from env vars (never hardcoded)."""
    keys: set[str] = set()
    multi = os.environ.get("HEATGUARD_API_KEYS", "")
    for item in multi.split(","):
        k = item.strip()
        if k:
            keys.add(k)
    single = os.environ.get("HEATGUARD_API_KEY", "").strip()
    if single:
        keys.add(single)
    return frozenset(keys)


def verify_api_key(provided: str | None, valid_keys: frozenset[str], required: bool) -> bool:
    """Constant-time API key check. When auth is optional and no keys configured, allow."""
    if not required and not valid_keys:
        return True
    if not provided or not valid_keys:
        return False
    return any(hmac.compare_digest(provided, k) for k in valid_keys)


@dataclass
class RateLimitResult:
    allowed: bool
    remaining: int
    retry_after_sec: int


class SlidingWindowRateLimiter:
    """Thread-safe in-memory per-client sliding-window rate limiter."""

    def __init__(self, max_requests: int = 120, window_sec: float = 60.0) -> None:
        self.max_requests = max(1, int(max_requests))
        self.window_sec = max(1.0, float(window_sec))
        self._lock = threading.Lock()
        self._buckets: dict[str, deque[float]] = {}

    def check(self, client_key: str, now: float | None = None) -> RateLimitResult:
        ts = time.monotonic() if now is None else now
        cutoff = ts - self.window_sec
        with self._lock:
            q = self._buckets.setdefault(client_key, deque())
            while q and q[0] <= cutoff:
                q.popleft()
            if len(q) >= self.max_requests:
                retry = max(1, int(self.window_sec - (ts - q[0])) + 1)
                return RateLimitResult(allowed=False, remaining=0, retry_after_sec=retry)
            q.append(ts)
            return RateLimitResult(allowed=True, remaining=self.max_requests - len(q), retry_after_sec=0)


def log_request(method: str, path: str, status_code: int, latency_ms: float, client: str) -> None:
    """Log HTTP request metadata without ever logging secrets or API keys."""
    logger.info("method=%s path=%s status=%d latency_ms=%.2f client=%s", method, path, status_code, latency_ms, client)
