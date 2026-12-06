from __future__ import annotations

import re
from dataclasses import dataclass
from hashlib import sha256

from app.core.config import Settings

_WORD_RE = re.compile(r"\S+")
TOKENS_PER_WORD = 1.3


@dataclass(frozen=True)
class ChunkData:
    ordinal: int
    content: str
    token_count: int
    content_hash: str


def _approx_tokens(word_count: int) -> int:
    return max(1, int(word_count * TOKENS_PER_WORD))


def chunk_text(text: str, filename: str, settings: Settings) -> list[ChunkData]:
    words = _WORD_RE.findall(text)
    if not words:
        return []

    words_per_chunk = max(1, int(settings.chunk_tokens / TOKENS_PER_WORD))
    overlap_words = max(0, int(settings.chunk_overlap / TOKENS_PER_WORD))
    step = max(1, words_per_chunk - overlap_words)

    chunks: list[ChunkData] = []
    seen_hashes: set[str] = set()
    start = 0
    while start < len(words):
        window = words[start : start + words_per_chunk]
        if not window:
            break
        body = " ".join(window)
        content = f"{filename} > document\n{body}"
        digest = sha256(content.encode("utf-8")).hexdigest()
        # Identical windows (repeated boilerplate) would violate the
        # (document_id, content_hash) uniqueness constraint and add no value.
        if digest not in seen_hashes:
            seen_hashes.add(digest)
            chunks.append(
                ChunkData(
                    ordinal=len(chunks),
                    content=content,
                    token_count=_approx_tokens(len(window)),
                    content_hash=digest,
                )
            )
        if start + words_per_chunk >= len(words):
            break
        start += step
    return chunks
