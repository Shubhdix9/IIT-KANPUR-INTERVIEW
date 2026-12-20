"""Content-addressed version store for duplicate detection and v1/v2 provenance."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any


def normalize_for_fingerprint(text: str) -> str:
    """Normalize whitespace for content-fingerprint comparison without mutating stored raw text."""
    return re.sub(r"\s+", " ", text.strip())


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclass
class DocumentVersion:
    doc_id: str
    version_id: str
    scope: str  # "public" | "matter-a" | "matter-b"
    filename: str
    path: str
    bytes_sha256: str
    text_sha256: str
    aliases: list[str]
    supersedes_version: str | None = None
    superseded_by: str | None = None
    is_current: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class VersionStore:
    """Tracks document identity, exact-byte duplicates, and immutable version chains."""

    def __init__(self) -> None:
        self._versions: dict[tuple[str, str], DocumentVersion] = {}
        self._by_bytes_hash: dict[str, tuple[str, str]] = {}

    def register_document(
        self,
        doc_id: str,
        version_id: str,
        scope: str,
        file_path: Path,
        extracted_text: str = "",
        supersedes_version: str | None = None,
    ) -> tuple[DocumentVersion, dict[str, Any]]:
        raw_bytes = file_path.read_bytes()
        b_hash = sha256_bytes(raw_bytes)
        t_hash = sha256_text(normalize_for_fingerprint(extracted_text)) if extracted_text else ""

        # Check exact-byte duplicate
        if b_hash in self._by_bytes_hash:
            orig_doc_id, orig_ver_id = self._by_bytes_hash[b_hash]
            orig = self._versions[(orig_doc_id, orig_ver_id)]
            rel_path = str(file_path)
            if rel_path not in orig.aliases and file_path.name != orig.filename:
                orig.aliases.append(file_path.name)
            return orig, {
                "status": "duplicate_exact_bytes",
                "matched_doc_id": orig_doc_id,
                "matched_version_id": orig_ver_id,
                "bytes_sha256": b_hash,
                "alias_added": file_path.name,
            }

        # Mark superseded version if updating an existing doc_id
        if supersedes_version is not None and (doc_id, supersedes_version) in self._versions:
            prev = self._versions[(doc_id, supersedes_version)]
            prev.is_current = False
            prev.superseded_by = version_id

        ver = DocumentVersion(
            doc_id=doc_id,
            version_id=version_id,
            scope=scope,
            filename=file_path.name,
            path=str(file_path),
            bytes_sha256=b_hash,
            text_sha256=t_hash,
            aliases=[file_path.name],
            supersedes_version=supersedes_version,
            is_current=True,
        )
        self._versions[(doc_id, version_id)] = ver
        self._by_bytes_hash[b_hash] = (doc_id, version_id)
        return ver, {
            "status": "registered_new",
            "doc_id": doc_id,
            "version_id": version_id,
            "bytes_sha256": b_hash,
        }

    def get_version(self, doc_id: str, version_id: str) -> DocumentVersion | None:
        return self._versions.get((doc_id, version_id))

    def get_current(self, doc_id: str) -> DocumentVersion | None:
        candidates = [v for (d, _), v in self._versions.items() if d == doc_id and v.is_current]
        return candidates[-1] if candidates else None

    def resolve_citation(self, doc_id: str, version_id: str) -> dict[str, Any]:
        """Resolve an old or current citation, warning if a newer copy exists."""
        ver = self.get_version(doc_id, version_id)
        if ver is None:
            return {"found": False, "doc_id": doc_id, "version_id": version_id}
        current = self.get_current(doc_id)
        return {
            "found": True,
            "version": ver.to_dict(),
            "is_superseded": not ver.is_current,
            "newer_version_id": current.version_id if (current and not ver.is_current) else None,
            "newer_filename": current.filename if (current and not ver.is_current) else None,
        }

    def active_version_map_hash(self, scope: str) -> str:
        """Hash of all current versions visible to `scope` for cache-key invalidation."""
        visible = sorted(
            (v.doc_id, v.version_id, v.bytes_sha256)
            for v in self._versions.values()
            if v.is_current and (v.scope == "public" or v.scope == scope)
        )
        return hashlib.sha256(json.dumps(visible).encode("utf-8")).hexdigest()[:16]
