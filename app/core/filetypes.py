"""Canonical ingestion file types and their validation metadata.

Kept in ``app.core`` so settings can validate the enabled allowlist without
importing the ingestion layer.
"""

from __future__ import annotations

SUPPORTED_FILE_TYPES: tuple[str, ...] = ("pdf", "docx", "txt", "md")

MIME_BY_TYPE: dict[str, frozenset[str]] = {
    "pdf": frozenset({"application/pdf"}),
    "docx": frozenset(
        {
            "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            "application/octet-stream",
            "application/zip",
        }
    ),
    "txt": frozenset({"text/plain", "application/octet-stream"}),
    "md": frozenset(
        {
            "text/markdown",
            "text/x-markdown",
            "text/plain",
            "application/octet-stream",
        }
    ),
}

# Only formats with a reliable signature are checked. TXT/MD are plain text.
MAGIC_BY_TYPE: dict[str, bytes] = {
    "pdf": b"%PDF",
    "docx": b"PK\x03\x04",
}


def file_type_from_name(name: str) -> str | None:
    if "." not in name:
        return None
    suffix = name.rsplit(".", 1)[-1].lower()
    return suffix if suffix in SUPPORTED_FILE_TYPES else None


def extension_for_type(file_type: str) -> str:
    return f".{file_type}"
