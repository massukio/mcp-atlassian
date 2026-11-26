"""In-memory, per-caller cache for downloaded Jira attachments.

Ported from the SharkyND/mcp-atlassian fork (``jira_download_attachments`` with
``return_content``, ``jira_list_cached_attachments``,
``jira_save_attachment_to_disk``, ``jira_construct_download_endpoint`` and the
``/download/{token}`` route).

Difference from the fork: the fork kept one process-wide cache, so on a shared
multi-user server any caller could list and read attachments that another
caller had downloaded with their own Jira permissions. Every entry here is
owned by the caller that stored it (an opaque fingerprint of the request
credentials, see :func:`current_owner`) and is only visible to that caller.
A download token is a bearer capability: whoever holds it may fetch that one
file until the token expires (max 10 minutes), as in the fork.
"""

from __future__ import annotations

import logging
import secrets
import threading
from collections import OrderedDict
from datetime import datetime, timedelta, timezone
from typing import Any

logger = logging.getLogger("mcp-atlassian.jira.attachment_cache")

DEFAULT_TTL_MINUTES = 10
DEFAULT_MAX_SIZE_MB = 100
MAX_DOWNLOAD_TOKEN_TTL_MINUTES = 10
LOCAL_OWNER = "local"


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def current_owner() -> str:
    """Return an opaque identifier of the caller of the current request.

    Over HTTP this is the session-owner fingerprint that ``UserTokenMiddleware``
    derives (keyed HMAC of the request credentials; never the credentials).
    Outside an HTTP request (stdio) the single local user owns everything.

    Raises:
        ValueError: For an HTTP request without an identifiable caller.
    """
    try:
        from fastmcp.server.dependencies import get_http_request

        request = get_http_request()
    except RuntimeError:
        return LOCAL_OWNER
    user = request.scope.get("user")
    access_token = getattr(user, "access_token", None)
    subject = getattr(access_token, "subject", None) or getattr(
        access_token, "client_id", None
    )
    if not subject:
        raise ValueError("Attachment cache requires an authenticated caller.")
    return f"{getattr(access_token, 'client_id', '')}:{subject}"


class AttachmentCache:
    """Size- and time-bounded LRU cache of attachment bytes, scoped per owner."""

    def __init__(
        self,
        ttl_minutes: int = DEFAULT_TTL_MINUTES,
        max_size_mb: int = DEFAULT_MAX_SIZE_MB,
    ) -> None:
        self._ttl = timedelta(minutes=ttl_minutes)
        self.ttl_minutes = ttl_minutes
        self._max_size_bytes = max_size_mb * 1024 * 1024
        self._items: OrderedDict[str, dict[str, Any]] = OrderedDict()
        self._tokens: dict[str, dict[str, Any]] = {}
        self._size = 0
        self._lock = threading.Lock()

    # -- internal helpers (call with the lock held) --------------------------
    def _remove(self, key: str) -> None:
        item = self._items.pop(key, None)
        if item is None:
            return
        self._size -= item["size"]
        for token, info in list(self._tokens.items()):
            if info["cache_key"] == key:
                self._tokens.pop(token, None)

    def _evict(self) -> None:
        now = _utcnow()
        for key, item in list(self._items.items()):
            if item["expires_at"] <= now:
                self._remove(key)
        for token, info in list(self._tokens.items()):
            if info["expires_at"] <= now:
                self._tokens.pop(token, None)

    def _latest(self, owner: str, issue_key: str, filename: str) -> str | None:
        found = None
        for key, item in self._items.items():
            if (
                item["owner"] == owner
                and item["issue_key"] == issue_key
                and item["filename"] == filename
            ):
                found = key
        return found

    @staticmethod
    def _public(key: str, item: dict[str, Any]) -> dict[str, Any]:
        return {
            "cache_key": key,
            "content": item["content"],
            "mime_type": item["mime_type"],
            "filename": item["filename"],
            "issue_key": item["issue_key"],
            "size": item["size"],
            "created_at": item["created_at"],
            "expires_at": item["expires_at"],
        }

    # -- public API ----------------------------------------------------------
    def store(
        self,
        owner: str,
        issue_key: str,
        filename: str,
        content: bytes,
        mime_type: str,
    ) -> str:
        """Store ``content`` for ``owner`` and return its cache key."""
        size = len(content)
        if size > self._max_size_bytes:
            raise ValueError(
                f"Attachment too large for cache ({size} bytes > "
                f"{self._max_size_bytes} bytes)"
            )
        with self._lock:
            self._evict()
            previous = self._latest(owner, issue_key, filename)
            if previous:
                self._remove(previous)
            while self._items and self._size + size > self._max_size_bytes:
                oldest = next(iter(self._items))
                self._remove(oldest)
            key = secrets.token_hex(8)
            now = _utcnow()
            self._items[key] = {
                "owner": owner,
                "issue_key": issue_key,
                "filename": filename,
                "content": bytes(content),
                "mime_type": mime_type,
                "size": size,
                "created_at": now,
                "expires_at": now + self._ttl,
            }
            self._size += size
            return key

    def get(self, owner: str, cache_key: str) -> dict[str, Any] | None:
        with self._lock:
            self._evict()
            item = self._items.get(cache_key)
            if item is None or item["owner"] != owner:
                return None
            self._items.move_to_end(cache_key)
            return self._public(cache_key, item)

    def get_by_issue_and_filename(
        self, owner: str, issue_key: str, filename: str
    ) -> dict[str, Any] | None:
        with self._lock:
            self._evict()
            key = self._latest(owner, issue_key, filename)
            if key is None:
                return None
            self._items.move_to_end(key)
            return self._public(key, self._items[key])

    def list_for(self, owner: str) -> list[dict[str, Any]]:
        with self._lock:
            self._evict()
            return [
                self._public(k, v) for k, v in self._items.items() if v["owner"] == owner
            ]

    def stats_for(self, owner: str) -> dict[str, Any]:
        items = self.list_for(owner)
        total = sum(i["size"] for i in items)
        return {
            "item_count": len(items),
            "total_size_bytes": total,
            "max_size_bytes": self._max_size_bytes,
            "utilization_percent": round(total / self._max_size_bytes * 100, 2)
            if self._max_size_bytes
            else 0,
        }

    def create_download_token(
        self, owner: str, issue_key: str, filename: str, ttl_minutes: int = 5
    ) -> dict[str, Any]:
        if not 1 <= ttl_minutes <= MAX_DOWNLOAD_TOKEN_TTL_MINUTES:
            raise ValueError(
                f"ttl_minutes must be between 1 and {MAX_DOWNLOAD_TOKEN_TTL_MINUTES}"
            )
        with self._lock:
            self._evict()
            key = self._latest(owner, issue_key, filename)
            if key is None:
                raise ValueError(
                    f"Attachment '{filename}' for issue '{issue_key}' is not cached. "
                    "Run jira_download_attachments with return_content=true first."
                )
            item = self._items[key]
            expires_at = min(
                _utcnow() + timedelta(minutes=ttl_minutes), item["expires_at"]
            )
            token = secrets.token_urlsafe(24)
            self._tokens[token] = {"cache_key": key, "expires_at": expires_at}
            return {
                "token": token,
                "expires_at": expires_at,
                "issue_key": issue_key,
                "filename": filename,
                "mime_type": item["mime_type"],
            }

    def get_by_download_token(self, token: str) -> dict[str, Any] | None:
        with self._lock:
            self._evict()
            info = self._tokens.get(token)
            if info is None:
                return None
            item = self._items.get(info["cache_key"])
            if item is None:
                self._tokens.pop(token, None)
                return None
            return self._public(info["cache_key"], item)

    def clear(self) -> None:
        with self._lock:
            self._items.clear()
            self._tokens.clear()
            self._size = 0


_cache: AttachmentCache | None = None
_cache_lock = threading.Lock()


def get_attachment_cache() -> AttachmentCache:
    global _cache
    with _cache_lock:
        if _cache is None:
            _cache = AttachmentCache()
        return _cache
