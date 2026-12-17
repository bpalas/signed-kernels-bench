import numpy as np
import pyarrow as pa
from pyarrow import ipc
from skb.graph import Graph, canonical, read_arrow, read_tsv, write_tsv


def write_arrow(path, **columns):
    table = pa.table(columns)
    with ipc.new_file(path, table.schema) as writer:
        writer.write_table(table)


def pairs_of(g):
    return {(int(a), int(b)): int(s) for a, b, s in zip(g.u, g.v, g.sign, strict=True)}


def test_read_arrow_pools_periods_by_weighted_sign(tmp_path):
    path = tmp_path / "edges.arrow"
    write_arrow(
        path,
        u=[0, 1, 0, 2, 3, 3, 4],
        v=[1, 0, 2, 0, 4, 4, 5],
        t=[1, 2, 1, 2, 1, 2, 1],
        sign=[1, 1, 1, -1, 1, -1, -1],
        weight=[1.0, 2.0, 1.0, 1.0, 1.0, 3.0, 2.0],
    )
    g = read_arrow(path)
    # (0,1) +1 +2 -> +; (0,2) +1 -1 cancels; (3,4) +1 -3 -> -; (4,5) -2 -> -
    assert g.n == 5
    assert pairs_of(g) == {(0, 1): 1, (2, 3): -1, (3, 4): -1}


def test_read_arrow_without_weight_uses_sign(tmp_path):
    path = tmp_path / "edges.arrow"
    write_arrow(path, u=[0, 0, 1, 1], v=[1, 1, 2, 2], t=[1, 2, 1, 2], sign=[1, -1, -1, -1])
    g = read_arrow(path)
    assert pairs_of(g) == {(0, 1): -1}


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
