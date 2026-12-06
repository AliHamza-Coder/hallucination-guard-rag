from __future__ import annotations

from dataclasses import replace

from app.retrieval.base import SearchHit


def rrf_fuse(rankings: list[list[SearchHit]], k: int = 60) -> list[SearchHit]:
    """Reciprocal rank fusion over independent ranked lists.

    score(d) = sum(1 / (k + rank + 1)) across lists. Raw scores are ignored,
    which is what lets BM25 and vector distances be combined honestly.
    """
    totals: dict[str, float] = {}
    by_id: dict[str, SearchHit] = {}
    for ranking in rankings:
        for rank, hit in enumerate(ranking):
            totals[hit.chunk_id] = totals.get(hit.chunk_id, 0.0) + 1.0 / (k + rank + 1)
            by_id.setdefault(hit.chunk_id, hit)
    fused = [replace(by_id[cid], score=score) for cid, score in totals.items()]
    fused.sort(key=lambda h: h.score, reverse=True)
    return fused


def _cosine(a: list[float], b: list[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b, strict=False))
    na = sum(x * x for x in a) ** 0.5
    nb = sum(y * y for y in b) ** 0.5
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


def mmr(
    hits: list[SearchHit],
    query_vector: list[float],
    k: int,
    lam: float = 0.7,
) -> list[SearchHit]:
    """Maximal marginal relevance: relevance minus redundancy."""
    candidates = list(hits)
    selected: list[SearchHit] = []
    while candidates and len(selected) < k:
        best = None
        best_score = float("-inf")
        for cand in candidates:
            if cand.vector:
                relevance = _cosine(cand.vector, query_vector)
                redundancy = max(
                    (_cosine(cand.vector, s.vector) for s in selected if s.vector),
                    default=0.0,
                )
            else:
                relevance = cand.score
                redundancy = 0.0
            score = lam * relevance - (1.0 - lam) * redundancy
            if score > best_score:
                best, best_score = cand, score
        if best is None:  # pragma: no cover
            break
        selected.append(best)
        candidates.remove(best)
    return selected
