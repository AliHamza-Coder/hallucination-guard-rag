from app.retrieval.base import SearchHit
from app.retrieval.fusion import mmr, rrf_fuse


def test_rrf_boosts_agreement():
    a = [SearchHit("1", "d", "f", "x", 0.9), SearchHit("2", "d", "f", "y", 0.8)]
    b = [SearchHit("2", "d", "f", "y", 0.7), SearchHit("3", "d", "f", "z", 0.6)]
    fused = rrf_fuse([a, b], k=60)
    assert fused[0].chunk_id == "2"


def test_mmr_prefers_diverse_results():
    hits = [
        SearchHit("a", "d", "f", "a", 0.9, vector=[1.0, 0.0]),
        SearchHit("b", "d", "f", "b", 0.89, vector=[0.99, 0.01]),
        SearchHit("c", "d", "f", "c", 0.1, vector=[0.0, 1.0]),
    ]
    selected = mmr(hits, query_vector=[1.0, 0.0], k=2, lam=0.3)
    assert [h.chunk_id for h in selected] == ["a", "c"]
