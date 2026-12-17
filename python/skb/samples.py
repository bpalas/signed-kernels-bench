"""Subsamples of real networks (BFS balls) and a planted two-camp control,
cached as .tsv under the data directory."""

from __future__ import annotations

import functools
import os
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import breadth_first_order, connected_components

from skb.graph import Graph, canonical, read_arrow, write_tsv


@functools.lru_cache(maxsize=2)
def _load_arrow(path: str) -> Graph:
    return read_arrow(Path(path))


def planted(target_edges: int, seed: int, noise: float = 0.1, mean_degree: int = 10) -> Graph:
    """Random graph with two planted camps: positive within, negative across,
    each sign flipped with probability `noise`."""
    rng = np.random.default_rng(seed)
    n = max(2 * target_edges // mean_degree, 10)
    camp = rng.integers(0, 2, n)
    keys = np.empty(0, np.int64)
    while len(keys) < target_edges:
        a = rng.integers(0, n, 2 * target_edges)
        b = rng.integers(0, n, 2 * target_edges)
        ok = a != b
        a, b = np.minimum(a, b)[ok], np.maximum(a, b)[ok]
        keys = np.unique(np.concatenate([keys, a * n + b]))
    keys = rng.permutation(keys)[:target_edges]
    a, b = keys // n, keys % n
    s = np.where(camp[a] == camp[b], 1, -1)
    s[rng.random(target_edges) < noise] *= -1
    return canonical(a, b, s)


def bfs_ball(g: Graph, target_edges: int, seed: int) -> Graph:
    """Nodes in BFS order from a random node of the largest connected component;
    the sample is the first `target_edges` edges ordered by the later BFS position
    of their ends, so the last layer is cut exactly at the target (ties random)."""
    if g.m == 0:
        raise ValueError("empty graph")
    rng = np.random.default_rng(seed)
    adj = sp.coo_matrix((np.ones(g.m), (g.u, g.v)), shape=(g.n, g.n)).tocsr()
    _, label = connected_components(adj, directed=False)
    edges_per_component = np.bincount(label[g.u], minlength=label.max() + 1)
    biggest = int(np.argmax(edges_per_component))
    if edges_per_component[biggest] < target_edges:
        raise ValueError(
            f"largest component has {edges_per_component[biggest]} edges, "
            f"fewer than the target {target_edges}"
        )
    start = int(rng.choice(np.flatnonzero(label == biggest)))
    order = breadth_first_order(adj, start, directed=False, return_predecessors=False)
    position = np.full(g.n, -1)
    position[order] = np.arange(len(order))
    idx = np.flatnonzero((position[g.u] >= 0) & (position[g.v] >= 0))
    later = np.maximum(position[g.u], position[g.v])
    chosen = idx[np.lexsort((rng.random(len(idx)), later[idx]))[:target_edges]]
    return canonical(g.u[chosen], g.v[chosen], g.sign[chosen])


def permuted(g: Graph, seed: int) -> Graph:
    rng = np.random.default_rng(seed)
    return Graph(g.n, g.u, g.v, rng.permutation(g.sign))


def ensure_sample(spec: dict, edges: int, seed: int, data_dir: Path, paper_data: Path | None) -> Path:
    """Path of the cached sample, building it on first use. `spec` is a
    network entry of the config: {name, synthetic: true} or {name, arrow}."""
    path = Path(data_dir) / "samples" / f"{spec['name']}-{edges}-s{seed}.tsv"
    if path.exists():
        return path
    if spec.get("synthetic"):
        g = planted(edges, seed)
    else:
        if paper_data is None:
            raise SystemExit("SIGNED_DATA is not set: it must point to data/processed of the paper repo")
        source = str((Path(paper_data) / spec["arrow"]).resolve())
        g = bfs_ball(_load_arrow(source), edges, seed)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    write_tsv(g, tmp)
    os.replace(tmp, path)
    return path
