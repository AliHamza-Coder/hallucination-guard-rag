from __future__ import annotations

from app.ingestion.chunker import chunk_text


def test_chunks_have_structural_header(settings):
    chunks = chunk_text("Sentence one. " * 900, "policy.pdf", settings)
    assert len(chunks) >= 1
    assert all("policy.pdf" in c.content for c in chunks)
    assert [c.ordinal for c in chunks] == list(range(len(chunks)))


def test_chunk_hash_stable(settings):
    a = chunk_text("hello world " * 400, "a.pdf", settings)
    b = chunk_text("hello world " * 400, "a.pdf", settings)
    assert [c.content_hash for c in a] == [c.content_hash for c in b]


def test_empty_text_yields_no_chunks(settings):
    assert chunk_text("   ", "a.pdf", settings) == []


def test_identical_windows_are_deduplicated(settings):
    chunks = chunk_text("word " * 3000, "a.pdf", settings)
    hashes = [c.content_hash for c in chunks]
    assert len(hashes) == len(set(hashes))
    assert [c.ordinal for c in chunks] == list(range(len(chunks)))
