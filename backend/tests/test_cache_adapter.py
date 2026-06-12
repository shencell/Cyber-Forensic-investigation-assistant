"""Unit tests for the hybrid-semantic-cache adapter layer.

Covers the invariants the adapter adds on top of library v0.1.1: positional
id-mapping survives rebuilds, and eviction-by-rebuild keeps FAISS positions
aligned with the metadata list.
"""

import numpy as np
import pytest
from hybrid_semantic_cache.vector_store import VectorStore

from app.middleware.semantic_cache import rebuild_excluding

DIM = 8


def _unit_vector(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    v = rng.standard_normal(DIM).astype("float32")
    return v / np.linalg.norm(v)


@pytest.fixture()
def store() -> VectorStore:
    """A store with three entries whose cache_ids are 10, 20, 30."""
    vs = VectorStore(dimension=DIM)
    vectors = np.stack([_unit_vector(s) for s in (1, 2, 3)])
    vs.add_to_index(vectors, [{"cache_id": i} for i in (10, 20, 30)])
    return vs


def test_search_returns_matching_metadata(store):
    score, meta = store.search(_unit_vector(2))
    assert meta == {"cache_id": 20}
    assert score == pytest.approx(1.0, abs=1e-5)


def test_search_on_empty_store_returns_none():
    empty = VectorStore(dimension=DIM)
    score, meta = empty.search(_unit_vector(1))
    assert meta is None
    assert score == 0.0


def test_rebuild_drops_only_excluded_ids(store):
    rebuilt = rebuild_excluding(store, {20}, DIM)
    assert rebuilt.index.ntotal == 2
    assert [m["cache_id"] for m in rebuilt.metadata] == [10, 30]

    # Positions must still line up: searching vector #3 returns cache_id 30.
    score, meta = rebuilt.search(_unit_vector(3))
    assert meta == {"cache_id": 30}
    assert score == pytest.approx(1.0, abs=1e-5)

    # The dropped entry no longer matches at high similarity.
    score, meta = rebuilt.search(_unit_vector(2))
    assert meta["cache_id"] != 20


def test_rebuild_excluding_everything_yields_empty(store):
    rebuilt = rebuild_excluding(store, {10, 20, 30}, DIM)
    assert rebuilt.index.ntotal == 0
    assert rebuilt.metadata == []


def test_rebuild_of_empty_store_is_empty():
    rebuilt = rebuild_excluding(VectorStore(dimension=DIM), {1}, DIM)
    assert rebuilt.index.ntotal == 0
