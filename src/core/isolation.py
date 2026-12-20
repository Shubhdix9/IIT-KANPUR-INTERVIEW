"""Strict client-matter isolation and namespace-locked caching."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any


VALID_MATTERS = {"matter-a", "matter-b"}
PUBLIC_SCOPE = "public"


class ClientIsolationError(PermissionError):
    """Raised when an operation attempts to access another client's private data."""


@dataclass
class AuditEvent:
    timestamp: str
    active_matter: str
    action: str
    target_scope: str
    allowed: bool
    detail: str


class IsolationGuard:
    """Enforces matter-a / matter-b / public boundaries across files, meetings, and caches."""

    def __init__(self, active_matter: str = "matter-a") -> None:
        self.set_active_matter(active_matter)
        self.audit_log: list[AuditEvent] = []

    def set_active_matter(self, matter_id: str) -> None:
        if matter_id not in VALID_MATTERS:
            raise ValueError(f"Invalid matter_id '{matter_id}'. Expected one of {sorted(VALID_MATTERS)}.")
        self.active_matter = matter_id

    @staticmethod
    def infer_scope_from_path(path_str: str) -> str:
        norm = path_str.replace("\\", "/")
        if "/matter-a/" in norm or "client_a_meeting" in norm:
            return "matter-a"
        if "/matter-b/" in norm:
            return "matter-b"
        return PUBLIC_SCOPE

    def check_access(self, resource_scope: str, action: str = "read", resource_id: str = "") -> bool:
        """Allow public resources or resources owned by active_matter; block cross-client access."""
        allowed = resource_scope == PUBLIC_SCOPE or resource_scope == self.active_matter
        detail = (
            f"Allowed {action} on '{resource_id}' (scope={resource_scope})"
            if allowed
            else f"BLOCKED {action} on '{resource_id}' (scope={resource_scope}) from active={self.active_matter}"
        )
        self.audit_log.append(
            AuditEvent(
                timestamp=datetime.now(timezone.utc).isoformat(),
                active_matter=self.active_matter,
                action=action,
                target_scope=resource_scope,
                allowed=allowed,
                detail=detail,
            )
        )
        if not allowed:
            raise ClientIsolationError(detail)
        return True

    def blocked_namespaces(self) -> list[str]:
        return sorted(m for m in VALID_MATTERS if m != self.active_matter)


@dataclass
class NamespaceCache:
    """Cache keyed by (matter_id, version_map_hash, query_hash, filter_hash)."""

    _store: dict[str, Any] = field(default_factory=dict)
    hits: int = 0
    misses: int = 0

    @staticmethod
    def make_key(
        matter_id: str,
        version_map_hash: str,
        query_text: str,
        filters: dict[str, Any] | None = None,
    ) -> str:
        payload = json.dumps(
            {
                "matter_id": matter_id,
                "version_map_hash": version_map_hash,
                "query": query_text,
                "filters": filters or {},
            },
            sort_keys=True,
            ensure_ascii=False,
        )
        digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]
        return f"{matter_id}:{digest}"

    def get(self, key: str, expected_matter: str) -> Any | None:
        if not key.startswith(f"{expected_matter}:"):
            raise ClientIsolationError(
                f"Cache key namespace mismatch: key '{key}' requested under '{expected_matter}'."
            )
        if key in self._store:
            self.hits += 1
            return self._store[key]
        self.misses += 1
        return None

    def set(self, key: str, value: Any, expected_matter: str) -> None:
        if not key.startswith(f"{expected_matter}:"):
            raise ClientIsolationError(
                f"Cache write namespace mismatch: key '{key}' under '{expected_matter}'."
            )
        self._store[key] = value
