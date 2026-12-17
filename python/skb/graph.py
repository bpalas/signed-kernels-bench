"""Common graph format: undirected simple signed graph with u < v and nodes
0..n-1, written as text so every implementation reads it without Arrow."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from pyarrow import ipc


@dataclass(frozen=True)
class Graph:
    n: int
    u: np.ndarray
    v: np.ndarray
    sign: np.ndarray

    @property
    def m(self) -> int:
        return len(self.u)


def canonical(u, v, sign) -> Graph:
    """Drop loops, merge repeated pairs by the sign of their summed sign (pairs
    that cancel are dropped) and relabel the remaining nodes 0..n-1."""
    u = np.asarray(u, np.int64)
    v = np.asarray(v, np.int64)
    s = np.asarray(sign, np.int64)
    keep = u != v
    a, b, s = np.minimum(u, v)[keep], np.maximum(u, v)[keep], s[keep]
    pairs, inverse = np.unique(np.column_stack([a, b]), axis=0, return_inverse=True)
    total = np.zeros(len(pairs), np.int64)
    np.add.at(total, inverse.reshape(-1), s)
    nonzero = total != 0
    pairs, total = pairs[nonzero], total[nonzero]
    nodes, index = np.unique(pairs.reshape(-1), return_inverse=True)
    index = index.reshape(-1, 2).astype(np.int64)
    return Graph(len(nodes), index[:, 0], index[:, 1], np.sign(total).astype(np.int8))


def write_tsv(g: Graph, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        f.write(f"{g.n} {g.m}\n")
        np.savetxt(f, np.column_stack([g.u, g.v, g.sign.astype(np.int64)]), fmt="%d")


def read_tsv(path: Path) -> Graph:
    with open(path) as f:
        n, m = map(int, f.readline().split())
        data = np.loadtxt(f, dtype=np.int64, ndmin=2) if m else np.zeros((0, 3), np.int64)
    return Graph(n, data[:, 0].copy(), data[:, 1].copy(), data[:, 2].astype(np.int8))


def read_arrow(path: Path) -> Graph:
    """Edges file of the paper repo (columns u, v, sign; any period column is
    pooled)."""
    with ipc.open_file(path) as reader:
        table = reader.read_all()
    return canonical(table["u"].to_numpy(), table["v"].to_numpy(), table["sign"].to_numpy())
