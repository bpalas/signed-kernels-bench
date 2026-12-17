import time

T0 = time.perf_counter()

import os

for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse
import json
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import scipy.sparse as sp
from numba import njit
from scipy.sparse.linalg import eigsh

from skb.graph import read_tsv

NO_ORDERS = np.zeros((0, 0), np.int64)


@njit(cache=True)
def build_csr(n, u, v, s):
    m = len(u)
    deg = np.zeros(n + 1, np.int64)
    for k in range(m):
        deg[u[k] + 1] += 1
        deg[v[k] + 1] += 1
    indptr = np.cumsum(deg)
    fill = indptr[:-1].copy()
    indices = np.empty(2 * m, np.int64)
    data = np.empty(2 * m, np.float64)
    for k in range(m):
        a, b, x = u[k], v[k], float(s[k])
        indices[fill[a]] = b
        data[fill[a]] = x
        fill[a] += 1
        indices[fill[b]] = a
        data[fill[b]] = x
        fill[b] += 1
    return indptr, indices, data


@njit(cache=True)
def shuffled(s, seed):
    np.random.seed(seed)
    t = s.copy()
    np.random.shuffle(t)
    return t


@njit(cache=True)
def pcd_search(indptr, indices, data, x0, orders, seed, alpha, beta, max_iter):
    n = len(indptr) - 1
    x = x0.copy()
    M = np.zeros((n, 3))
    sizes = np.zeros(3)
    for j in range(n):
        if x[j] == 0:
            continue
        sizes[x[j]] += 1
        for p in range(indptr[j], indptr[j + 1]):
            M[indices[p], x[j]] += data[p]
    gains = np.zeros(3)
    replay = orders.shape[0] > 0
    if not replay:
        np.random.seed(seed)
    for it in range(max_iter):
        order = orders[it] if replay else np.random.permutation(n)
        changed = False
        for i in order:
            orig = x[i]
            eta = M[i, 1] + M[i, 2]
            gains[0] = 0.0
            for c in range(1, 3):
                sc = sizes[c] - (1.0 if orig == c else 0.0)
                gains[c] = (1 + alpha) * M[i, c] - alpha * eta - beta * (2 * sc + 1)
            best = 0
            for c in range(1, 3):
                if gains[c] > gains[best]:
                    best = c
            if best != orig and gains[best] > gains[orig] + 1e-12:
                for p in range(indptr[i], indptr[i + 1]):
                    if orig > 0:
                        M[indices[p], orig] -= data[p]
                    if best > 0:
                        M[indices[p], best] += data[p]
                if orig > 0:
                    sizes[orig] -= 1
                if best > 0:
                    sizes[best] += 1
                x[i] = best
                changed = True
        if not changed:
            break
    return x


@njit(cache=True)
def counts(indptr, indices, data, x):
    ip = in_ = ep = en = 0.0
    n = len(indptr) - 1
    for j in range(n):
        for p in range(indptr[j], indptr[j + 1]):
            i = indices[p]
            if i < j and x[i] != 0 and x[j] != 0:
                if x[i] == x[j]:
                    if data[p] > 0:
                        ip += data[p]
                    else:
                        in_ -= data[p]
                elif data[p] < 0:
                    en -= data[p]
                else:
                    ep += data[p]
    return ip, in_, ep, en


def objective(csr, x, alpha, beta):
    ip, in_, ep, en = counts(*csr, x)
    return (ip - in_) + alpha * (en - ep) - beta * (np.sum(x == 1) ** 2 + np.sum(x == 2) ** 2)


def pol_e(csr, x):
    ip, in_, ep, en = counts(*csr, x)
    total = ip + in_ + ep + en
    return float("nan") if total == 0 else (ip + en - in_ - ep) / total


def to_scipy(csr, n):
    return sp.csr_matrix((csr[2], csr[1], csr[0]), shape=(n, n))


def leading(A, n):
    vals, vecs = eigsh(A, k=1, which="LA", v0=np.full(n, 1 / np.sqrt(n)), tol=1e-10,
                       ncv=min(n, 60))
    u = vecs[:, 0] / np.linalg.norm(vecs[:, 0])
    if u[np.argmax(np.abs(u))] < 0:
        u = -u
    return float(vals[0]), u


def vmhwm_mb():
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith("VmHWM:"):
                return int(line.split()[1]) / 1024
    raise RuntimeError("VmHWM not found")


class Kernels:
    def __init__(self, g):
        self.g = g
        self.beta = 1 / g.n

    def permute(self, seed):
        return build_csr(self.g.n, self.g.u, self.g.v, shuffled(self.g.sign, seed))

    def random_start(self, seed):
        return np.random.default_rng(seed).integers(0, 3, self.g.n)

    def random_search(self, csr, seed):
        return pcd_search(*csr, self.random_start(seed), NO_ORDERS, seed, 1.0, self.beta, 50)

    def cl1_replicate(self, seed):
        csr = self.permute(seed)
        _, u = leading(to_scipy(csr, self.g.n), self.g.n)
        candidates = [self.random_search(csr, seed * 7 + r) for r in range(1, 6)]
        init = np.where(u >= 0, 1, 2).astype(np.int64)
        candidates.append(pcd_search(*csr, init, NO_ORDERS, seed * 7 + 6, 1.0, self.beta, 50))
        scores = [objective(csr, x, 1.0, self.beta) for x in candidates]
        return pol_e(csr, candidates[int(np.argmax(scores))])

    def prepare(self, kernel, seed):
        if kernel == "leading_eigen":
            return to_scipy(self.permute(seed), self.g.n)
        if kernel == "pcd_local_search":
            return self.permute(seed), self.random_start(seed)
        return None

    def execute(self, kernel, seed, inputs):
        t = time.perf_counter()
        if kernel == "permute_signs":
            self.permute(seed)
        elif kernel == "cl1_replicate":
            self.cl1_replicate(seed)
        elif kernel == "leading_eigen":
            leading(inputs, self.g.n)
        elif kernel == "pcd_local_search":
            csr, x0 = inputs
            x = pcd_search(*csr, x0, NO_ORDERS, seed, 1.0, self.beta, 50)
            objective(csr, x, 1.0, self.beta)
        else:
            raise SystemExit(f"unknown kernel {kernel}")
        return time.perf_counter() - t

    def run(self, kernel, seed):
        return self.execute(kernel, seed, self.prepare(kernel, seed))


_WORKER = None


def _init(path, kernel):
    global _WORKER
    _WORKER = Kernels(read_tsv(path))
    _WORKER.run(kernel, 10**9)


def _cl1(seed):
    return _WORKER.cl1_replicate(seed)


def _bench_worker(k, kernel, warm_seeds, seeds, barrier, queue):
    for s in warm_seeds:
        k.run(kernel, s)
    inputs = {s: k.prepare(kernel, s) for s in seeds}
    barrier.wait()
    for s in seeds:
        k.execute(kernel, s, inputs[s])
    barrier.wait()
    queue.put(vmhwm_mb())


def measure_threaded(k, a, warm_seeds, seeds):
    ctx = mp.get_context("fork")
    barrier = ctx.Barrier(a.threads + 1)
    queue = ctx.Queue()
    procs = [
        ctx.Process(target=_bench_worker, args=(k, a.kernel, warm_seeds, seeds[i::a.threads], barrier, queue))
        for i in range(a.threads)
    ]
    for p in procs:
        p.start()
    barrier.wait(timeout=3600)
    print(f"startup,{time.perf_counter() - T0}", flush=True)
    t = time.perf_counter()
    barrier.wait(timeout=3600)
    wall = time.perf_counter() - t
    worker_mb = [queue.get() for _ in procs]
    for p in procs:
        p.join()
    print(f"{a.kernel},{a.threads},-1,{wall / a.reps},{vmhwm_mb() + sum(worker_mb)}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("sub")
    for flag in ("--graph", "--kernel", "--fixture"):
        parser.add_argument(flag)
    for flag in ("--reps", "--warmup", "--threads", "--seed"):
        parser.add_argument(flag, type=int, default=1)
    a = parser.parse_args()
    g = read_tsv(a.graph)
    k = Kernels(g)
    if a.sub == "measure":
        warm_seeds = [a.seed + 1_000_000 + w for w in range(1, a.warmup + 1)]
        seeds = [a.seed + r for r in range(1, a.reps + 1)]
        if a.threads == 1:
            for s in warm_seeds:
                k.run(a.kernel, s)
            print(f"startup,{time.perf_counter() - T0}")
            for r, s in enumerate(seeds, 1):
                print(f"{a.kernel},1,{r},{k.run(a.kernel, s)},{vmhwm_mb()}")
        else:
            measure_threaded(k, a, warm_seeds, seeds)
    elif a.sub == "eig":
        value, u = leading(to_scipy(build_csr(g.n, g.u, g.v, g.sign), g.n), g.n)
        print(json.dumps({"value": value, "vector": u.tolist()}))
    elif a.sub == "pcd-replay":
        with open(a.fixture) as f:
            fx = json.load(f)
        csr = build_csr(g.n, g.u, g.v, g.sign)
        orders = np.asarray(fx["pcd"]["orders"], np.int64)
        x = pcd_search(*csr, np.asarray(fx["pcd"]["x0"], np.int64), orders, 0, 1.0, 1 / g.n, 50)
        print(json.dumps({"x": x.tolist(), "objective": objective(csr, x, 1.0, 1 / g.n)}))
    elif a.sub == "cl1-stats":
        seeds = [a.seed + r for r in range(1, a.reps + 1)]
        if a.threads == 1:
            vals = [k.cl1_replicate(s) for s in seeds]
        else:
            with ProcessPoolExecutor(a.threads, initializer=_init, initargs=(a.graph, "cl1_replicate")) as pool:
                vals = list(pool.map(_cl1, seeds))
        vals = np.asarray(vals)
        print(json.dumps({"mean": float(vals.mean()), "sd": float(vals.std(ddof=1)), "reps": len(vals)}))
    else:
        raise SystemExit(f"unknown subcommand {a.sub}")


if __name__ == "__main__":
    main()
