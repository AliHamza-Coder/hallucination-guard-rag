from __future__ import annotations

import re
import time
from collections import defaultdict

from app.core.config import Settings
from app.core.errors import CompanyAIError, RateLimited

ALLOWED_EXTENSIONS = {".pdf"}
ALLOWED_MIME = {"application/pdf"}


def sanitize_filename(name: str | None) -> str:
    if not name:
        return "upload.pdf"
    base = name.replace("\\", "/").split("/")[-1]
    base = re.sub(r"[\x00-\x1f\x7f]", "", base).strip()
    if not base or base in {".", ".."}:
        return "upload.pdf"
    return base[:200]


def validate_upload(
    filename: str | None,
    content_type: str | None,
    head: bytes,
    size: int,
    settings: Settings,
) -> None:
    safe = sanitize_filename(filename)
    suffix = "." + safe.rsplit(".", 1)[-1].lower() if "." in safe else ""
    if suffix not in ALLOWED_EXTENSIONS:
        raise CompanyAIError("invalid_file_type", "Only PDF uploads are supported")
    if content_type and content_type.split(";")[0].strip() not in ALLOWED_MIME:
        raise CompanyAIError("invalid_file_type", "Content-Type must be application/pdf")
    if not head.startswith(b"%PDF"):
        raise CompanyAIError("invalid_file_type", "File is not a valid PDF")
    if size > settings.max_upload_mb * 1024 * 1024:
        raise CompanyAIError(
            "file_too_large", f"File exceeds {settings.max_upload_mb} MB limit", 413
        )
    if size == 0:
        raise CompanyAIError("empty_file", "Uploaded file is empty")


class TokenBucket:
    """Simple in-memory per-key token bucket (single process)."""

    def __init__(self, rate_per_min: int, burst: int | None = None):
        self.rate = rate_per_min / 60.0
        self.capacity = float(burst or rate_per_min)
        self._state: dict[str, tuple[float, float]] = defaultdict(
            lambda: (self.capacity, time.monotonic())
        )

    def allow(self, key: str) -> bool:
        tokens, last = self._state[key]
        now = time.monotonic()
        tokens = min(self.capacity, tokens + (now - last) * self.rate)
        if tokens < 1.0:
            self._state[key] = (tokens, now)
            return False
        self._state[key] = (tokens - 1.0, now)
        return True


def enforce_rate(bucket: TokenBucket, key: str) -> None:
    if not bucket.allow(key):
        raise RateLimited()
