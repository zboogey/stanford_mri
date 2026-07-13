import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Optional

from app.core.config import VOLUME_TTL_SECONDS


@dataclass
class _Entry:
    data: Any
    created_at: float = field(default_factory=time.time)


class VolumeStore:
    """Ephemeral in-memory cache keyed by uuid4, with TTL eviction.

    This is not a database: it exists only so a large NIfTI upload (or an
    expensive 3D inference result) doesn't have to be resent on every
    slice-change request. Nothing here is exposed as history, and it is
    cleared on process restart.
    """

    def __init__(self, ttl_seconds: int = VOLUME_TTL_SECONDS):
        self._ttl = ttl_seconds
        self._store: dict[str, _Entry] = {}
        self._lock = threading.Lock()

    def put(self, data: Any, key: Optional[str] = None) -> str:
        key = key or uuid.uuid4().hex
        with self._lock:
            self._sweep()
            self._store[key] = _Entry(data=data)
        return key

    def get(self, key: str) -> Any:
        with self._lock:
            entry = self._store.get(key)
        return entry.data if entry else None

    def update(self, key: str, data: Any) -> None:
        with self._lock:
            self._store[key] = _Entry(data=data)

    def _sweep(self) -> None:
        now = time.time()
        expired = [k for k, e in self._store.items() if now - e.created_at > self._ttl]
        for k in expired:
            del self._store[k]


# One store for uploaded/processed in-memory volumes (arrays), one for
# on-disk downloadable output files (paths).
volume_store = VolumeStore()
download_store = VolumeStore()
