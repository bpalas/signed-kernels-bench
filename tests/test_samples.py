import numpy as np
import pytest
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
from skb.graph import Graph, canonical, read_tsv
from skb.samples import bfs_ball, ensure_sample, permuted, planted


def ring(n):
    u = np.arange(n)
    return canonical(u, (u + 1) % n, np.where(u % 2 == 0, 1, -1))


def test_planted_has_exact_edges_and_two_camps():
    g = planted(2000, seed=3)
    assert g.m == 2000
    assert set(np.unique(g.sign)) == {-1, 1}
    assert abs(g.n - 400) < 80


def test_bfs_ball_has_exact_edges_and_is_connected_prefix():
    g = planted(5000, seed=1)
    s = bfs_ball(g, 1200, seed=2)
    assert s.m == 1200
    assert np.all(s.u < s.v)
    assert connected_components(
        sp.coo_matrix((np.ones(s.m), (s.u, s.v)), shape=(s.n, s.n)), directed=False
    )[0] == 1
    again = bfs_ball(g, 1200, seed=2)
    assert np.array_equal(s.u, again.u) and np.array_equal(s.v, again.v)
    assert np.array_equal(s.sign, again.sign)


def test_bfs_ball_rejects_too_large_target():
    with pytest.raises(ValueError):
        bfs_ball(ring(10), 100, seed=0)


def test_bfs_ball_uses_largest_component():
    u = np.arange(100)
    g = canonical(
        np.concatenate([u, u + 100]),
        np.concatenate([(u + 1) % 100, (u + 1) % 100 + 100]),
        np.ones(200),
    )
    assert g.m == 200
    with pytest.raises(ValueError):
        bfs_ball(g, 150, seed=0)
    assert bfs_ball(g, 80, seed=0).m == 80


def test_bfs_ball_rejects_empty_graph():
    empty = Graph(0, np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros(0, np.int8))
    with pytest.raises(ValueError):
        bfs_ball(empty, 10, seed=0)


def test_permuted_keeps_topology_and_sign_counts():
    g = planted(1000, seed=4)
    h = permuted(g, seed=5)
    assert np.array_equal(g.u, h.u) and np.array_equal(g.v, h.v)
    assert (h.sign == -1).sum() == (g.sign == -1).sum()
    assert not np.array_equal(g.sign, h.sign)


def test_ensure_sample_caches(tmp_path):
    spec = {"name": "planted", "synthetic": True}
    path = ensure_sample(spec, 500, 1, tmp_path, paper_data=None)
    first = path.stat().st_mtime_ns
    again = ensure_sample(spec, 500, 1, tmp_path, paper_data=None)
    assert again == path and path.stat().st_mtime_ns == first
    assert path.name == "planted-500-s1-v2.tsv"
    assert read_tsv(path).m == 500
