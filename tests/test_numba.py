import numpy as np
from skb.numba_impl import build_csr, counts, pcd_search


def test_build_csr_is_symmetric():
    indptr, indices, data = build_csr(3, np.array([0, 1]), np.array([1, 2]), np.array([1, -1], np.int8))
    assert list(indptr) == [0, 1, 3, 4]
    assert sorted(zip(indices[1:3], data[1:3])) == [(0, 1.0), (2, -1.0)]


def test_pcd_search_separates_two_camps():
    u, v, s = [], [], []
    for i in range(8):
        for j in range(i + 1, 8):
            u.append(i); v.append(j); s.append(1 if (i < 4) == (j < 4) else -1)
    indptr, indices, data = build_csr(8, np.array(u), np.array(v), np.array(s, np.int8))
    x0 = np.array([1, 1, 1, 2, 2, 2, 2, 1], np.int64)
    x = pcd_search(indptr, indices, data, x0, np.zeros((0, 8), np.int64), 7, 1.0, 1 / 8, 50)
    assert len(set(x[:4])) == 1 and len(set(x[4:])) == 1 and x[0] != x[4] and 0 not in x
    ip, in_, ep, en = counts(indptr, indices, data, x)
    assert (ip, in_, ep, en) == (12.0, 0.0, 0.0, 16.0)
