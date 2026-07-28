import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from app.core.config import MAX_DOWNLOAD_STORE_BYTES, MAX_VOLUME_STORE_BYTES, VOLUME_TTL_SECONDS


class StoreCapacityError(RuntimeError):
    """Raised when retaining a new in-memory volume would exceed the configured limit."""


@dataclass
class _Entry:
    data: Any
    size_bytes: int
    created_at: float = field(default_factory=time.time)


class VolumeStore:
    """Ephemeral in-memory cache keyed by uuid4, with TTL eviction.

    This is not a database: it exists only so a large NIfTI upload (or an
    expensive 3D inference result) doesn't have to be resent on every
    slice-change request. Nothing here is exposed as history, and it is
    cleared on process restart.
    """

    def __init__(
        self,
        ttl_seconds: int = VOLUME_TTL_SECONDS,
        max_bytes: Optional[int] = None,
        on_evict=None,
        size_estimator=None,
    ):
        self._ttl = ttl_seconds
        self._max_bytes = max_bytes
        self._store: dict[str, _Entry] = {}
        self._lock = threading.Lock()
        self._on_evict = on_evict
        self._size_estimator = size_estimator or _estimate_size

    def put(self, data: Any, key: Optional[str] = None) -> str:
        key = key or uuid.uuid4().hex
        size_bytes = self._size_estimator(data)
        expired = []
        try:
            with self._lock:
                expired = self._sweep_locked()
                self._ensure_capacity_locked(size_bytes)
                self._store[key] = _Entry(data=data, size_bytes=size_bytes)
        except Exception:
            self._cleanup(expired)
            raise
        self._cleanup(expired)
        return key

    def get(self, key: str) -> Any:
        with self._lock:
            expired = self._sweep_locked()
            entry = self._store.get(key)
        self._cleanup(expired)
        return entry.data if entry else None

    def update(self, key: str, data: Any) -> bool:
        size_bytes = self._size_estimator(data)
        expired = []
        try:
            with self._lock:
                expired = self._sweep_locked()
                previous = self._store.get(key)
                if previous is None:
                    updated = False
                else:
                    self._ensure_capacity_locked(size_bytes, replacing=previous.size_bytes)
                    self._store[key] = _Entry(data=data, size_bytes=size_bytes)
                    updated = True
        except Exception:
            self._cleanup(expired)
            raise
        self._cleanup(expired)
        return updated

    def purge_expired(self) -> None:
        """Evict expired entries and run their optional resource cleanup."""
        with self._lock:
            expired = self._sweep_locked()
        self._cleanup(expired)

    def _sweep_locked(self) -> list[Any]:
        now = time.time()
        expired = [k for k, e in self._store.items() if now - e.created_at > self._ttl]
        return [self._store.pop(k).data for k in expired]

    def _ensure_capacity_locked(self, size_bytes: int, replacing: int = 0) -> None:
        if self._max_bytes is None:
            return
        if size_bytes > self._max_bytes or self._current_size_locked() - replacing + size_bytes > self._max_bytes:
            raise StoreCapacityError("In-memory volume cache is full; retry after existing volumes expire")

    def _current_size_locked(self) -> int:
        return sum(entry.size_bytes for entry in self._store.values())

    def _cleanup(self, entries: list[Any]) -> None:
        if self._on_evict is None:
            return
        for entry in entries:
            try:
                self._on_evict(entry)
            except Exception:
                # Eviction must not make an API request fail because a stale
                # temporary file has already been removed by another process.
                pass


def _delete_download_file(entry: Any) -> None:
    if isinstance(entry, dict):
        path = entry.get("path")
        if path is not None:
            Path(path).unlink(missing_ok=True)


def _download_size(entry: Any) -> int:
    if isinstance(entry, dict) and entry.get("path") is not None:
        try:
            return Path(entry["path"]).stat().st_size
        except OSError:
            return 0
    return 0


def _estimate_size(value: Any, seen: Optional[set[int]] = None) -> int:
    """Approximate bytes retained by NumPy arrays, tensors, and nested cache entries."""
    seen = seen or set()
    value_id = id(value)
    if value_id in seen:
        return 0
    seen.add(value_id)
    if isinstance(value, dict):
        return sum(_estimate_size(item, seen) for item in value.values())
    if isinstance(value, (list, tuple)):
        return sum(_estimate_size(item, seen) for item in value)
    nbytes = getattr(value, "nbytes", None)
    if nbytes is not None:
        return int(nbytes)
    if hasattr(value, "numel") and hasattr(value, "element_size"):
        return int(value.numel() * value.element_size())
    return 0


# One store for uploaded/processed in-memory volumes (arrays), one for
# on-disk downloadable output files (paths).
volume_store = VolumeStore(max_bytes=MAX_VOLUME_STORE_BYTES)
download_store = VolumeStore(
    max_bytes=MAX_DOWNLOAD_STORE_BYTES,
    on_evict=_delete_download_file,
    size_estimator=_download_size,
)
