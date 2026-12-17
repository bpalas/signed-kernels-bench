import numpy as np
from skb.graph import Graph, canonical, read_tsv, write_tsv


def test_canonical_merges_orients_and_relabels():
    g = canonical(u=[5, 7, 7, 9, 3], v=[7, 5, 9, 9, 7], sign=[1, 1, -1, 1, -1])
    # (5,7) twice with +1 -> +1; (7,9) -1; (9,9) loop dropped; (3,7) -1
    assert g.n == 4
    assert np.all(g.u < g.v)
    pairs = {(int(a), int(b)): int(s) for a, b, s in zip(g.u, g.v, g.sign)}
    assert pairs == {(1, 2): 1, (2, 3): -1, (0, 2): -1}


def test_canonical_drops_pairs_that_cancel_and_their_isolated_nodes():
    g = canonical(u=[0, 1, 0], v=[1, 0, 2], sign=[1, -1, 1])
    assert g.n == 2 and g.m == 1 and int(g.sign[0]) == 1


def test_tsv_round_trip(tmp_path):
    g = canonical(u=[0, 1, 2], v=[1, 2, 0], sign=[1, -1, -1])
    path = tmp_path / "g.tsv"
    write_tsv(g, path)
    h = read_tsv(path)
    assert isinstance(h, Graph)
    assert h.n == g.n and np.array_equal(h.u, g.u) and np.array_equal(h.v, g.v)
    assert np.array_equal(h.sign, g.sign)
    assert path.read_text().splitlines()[0] == "3 3"
