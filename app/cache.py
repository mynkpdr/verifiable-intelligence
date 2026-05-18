from __future__ import annotations

import threading
from collections import OrderedDict
from dataclasses import dataclass
from time import monotonic


@dataclass(frozen=True)
class CacheEntry[T]:
    expires_at: float
    value: T


class TTLCache[T]:
    """Small thread-safe LRU cache with optional TTL."""

    def __init__(self, ttl_seconds: int, max_entries: int) -> None:
        self.ttl_seconds = ttl_seconds
        self.max_entries = max_entries
        self._lock = threading.Lock()
        self._entries: OrderedDict[str, CacheEntry[T]] = OrderedDict()

    def get(self, key: str) -> T | None:
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                return None
            if self.ttl_seconds > 0 and entry.expires_at < monotonic():
                self._entries.pop(key, None)
                return None
            self._entries.move_to_end(key)
            return entry.value

    def set(self, key: str, value: T) -> None:
        with self._lock:
            expires_at = monotonic() + self.ttl_seconds if self.ttl_seconds else float("inf")
            self._entries[key] = CacheEntry(expires_at=expires_at, value=value)
            self._entries.move_to_end(key)
            while len(self._entries) > self.max_entries:
                self._entries.popitem(last=False)
