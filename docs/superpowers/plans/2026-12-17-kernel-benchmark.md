# Kernel Benchmark Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Medir la réplica del nulo de Cl1 (permutar signos, vector propio líder, búsqueda local de PCD) en Julia, Rust, C++ y Python+Numba sobre submuestras de 10k a 1M aristas, con paridad verificada, modos `quick` y `full`, y un reporte que aplica la regla de decisión del spec.

**Architecture:** Python orquesta: arma submuestras (bolas BFS y control plantado) en un formato de texto común, verifica paridad contra fixtures exportados por Julia, lanza cada implementación como proceso aparte con la misma interfaz de línea de comandos y agrega filas a un CSV. Cada implementación es un binario o script independiente; ninguna depende de otra.

**Tech Stack:** Python 3.12 (numpy, scipy, pyarrow, pyyaml, numba, matplotlib, pytest), Julia 1.10+ (SignedRoles del repo del paper, JSON3), Rust stable (rand, rand_xoshiro, rayon, nalgebra, serde_json, libc), C++17 (Eigen 3, Spectra 1.1, nlohmann/json, OpenMP, CMake).

**Spec:** `docs/superpowers/specs/2026-12-17-kernel-benchmark-design.md`.

---

## Decisiones que precisan el spec

Estas decisiones salen de escribir el plan y se reflejan en el spec en la Task 14:

1. **Formato común de grafo: texto, no Arrow.** Las cuatro implementaciones leen el mismo archivo `.tsv`. Primera línea `n m`; luego `m` líneas `u v s`, con `u < v`, nodos `0..n-1` y `s` en {1, -1}. Así ni Rust ni C++ necesitan Arrow. La lectura cuenta como arranque, no como réplica.
2. **Sin bindings de Python en esta etapa.** Se mide con binarios. El spec pedía PyO3 y pybind11, pero no influyen en los tiempos. Solo se verifica que el crate de Rust compila como wheel en la CI (Task 13).
3. **El algoritmo de `permute_signs` en Rust, C++ y Numba:** barajar los signos de la lista de aristas `u < v` (Fisher-Yates) y reconstruir el CSR simétrico por conteo, en O(n+m). Julia usa su `permute_signs` actual (`sparse()`, que ordena). El reporte lo anota.
4. **Semillas:** la réplica `r` usa la semilla `seed + r` en el generador de cada lenguaje: `Xoshiro` en Julia, `Xoshiro256PlusPlus` en Rust, `mt19937_64` en C++ y el generador global de NumPy dentro de Numba. Los valores no coinciden entre lenguajes; la paridad se prueba con entradas fijas.
5. **Con más de un hilo** cada medición es una sola fila con `rep = -1` y `seconds` = tiempo total / réplicas.

## Interfaz común de las implementaciones

Todas aceptan exactamente estos subcomandos (`<impl>` es el comando de cada una, ver `python/skb/impls.py`):

```
<impl> measure --graph G.tsv --kernel K --reps R --warmup W --threads T --seed S
    stdout: una línea "startup,<segundos>" y luego filas
            "<kernel>,<threads>,<rep>,<segundos>,<peak_rss_mb>"
<impl> eig --graph G.tsv
    stdout: JSON {"value": λ1, "vector": [...]}
<impl> pcd-replay --graph G.tsv --fixture F.json
    stdout: JSON {"x": [...], "objective": f}
<impl> cl1-stats --graph G.tsv --reps R --seed S --threads T
    stdout: JSON {"mean": m, "sd": s, "reps": R}
```

Los kernels son `permute_signs`, `leading_eigen`, `pcd_local_search` y `cl1_replicate`, con estas definiciones:

- **`permute_signs`:** se mide solo la permutación y la reconstrucción de la matriz.
- **`leading_eigen`:** el grafo se permuta fuera del tiempo medido. Se mide el mayor valor propio algebraico y su vector, con vector inicial 1/√n y tolerancia 1e-10. El vector se normaliza y se fija su signo para que la entrada de mayor módulo sea positiva.
- **`pcd_local_search`:** el grafo se permuta fuera del tiempo medido. Se mide una búsqueda local desde una partición inicial aleatoria en {0,1,2}, con un orden de visita aleatorio en cada barrido. Parámetros: k = 2, α = 1, β = 1/n, máximo 50 barridos.
- **`cl1_replicate`:** se mide todo junto. Permuta los signos, calcula el vector propio líder y corre PCD con 5 reinicios aleatorios más uno desde los lados del vector propio (lado + al bloque 1, lado − al bloque 2). Se queda con la partición de mayor objetivo (la primera en caso de empate) y calcula POL_e.

Las definiciones de PCD replican exactamente `pcd_local_search` y `pcd_objective` de `julia/SignedRoles/src/pcd.jl` en el repo del paper:

- Etiquetas: 0 neutro, 1 y 2 bloques.
- `M[i,c]` es la suma de los signos de los vecinos de i asignados al bloque c, y `η_i = M[i,1] + M[i,2]`.
- La ganancia del bloque neutro es 0. La del bloque c es `(1+α)M[i,c] − α·η_i − β(2·s_c + 1)`, donde `s_c` es el tamaño del bloque c sin contar a i.
- Se elige el primer máximo y solo se mueve si supera la ganancia actual en más de 1e-12.
- Termina cuando un barrido completo no cambia nada.
- `objective = (N⁺intra − N⁻intra) + α(N⁻inter − N⁺inter) − β(|S1|² + |S2|²)`, contando cada arista una vez y solo entre nodos asignados.
- `POL_e = (N⁺intra + N⁻inter − N⁻intra − N⁺inter) / total` sobre las mismas aristas, NaN si no hay ninguna.

## Mapa de archivos

```
pyproject.toml                       paquete skb (python/skb), extras dev
python/skb/__init__.py
python/skb/graph.py                  Graph, canonical, read/write .tsv, read_arrow
python/skb/samples.py                bfs_ball, planted, permuted, ensure_sample
python/skb/fixtures.py               genera fixtures/graphs/*.tsv
python/skb/numba_impl.py             implementación Numba (CLI)
python/skb/impls.py                  comando de cada implementación y llamadas
python/skb/runner.py                 orquestación, CSV, timeouts, paridad
python/skb/report.py                 tabla, curva de escala, regla de decisión
bench.py                             CLI: python bench.py --mode quick|full|ci
report.py                            CLI: python report.py results/<modo>
configs/quick.yaml, full.yaml, ci.yaml
julia/setup.jl                       entorno con SignedRoles del repo del paper
julia/common.jl                      lectura y kernels compartidos
julia/bench.jl                       CLI de Julia
julia/export_fixtures.jl             fixtures de referencia
rust/Cargo.toml, rust/src/{main,graph,eig,pcd}.rs
cpp/CMakeLists.txt, cpp/src/main.cpp
fixtures/graphs/*.tsv, fixtures/*.json
tests/test_graph.py, test_samples.py, test_numba.py, test_parity.py,
      test_runner.py, test_report.py
.github/workflows/ci.yml
```

---

### Task 0: Entorno (lo corre Benjamín: requiere sudo e internet)

**Files:** ninguno.

- [ ] **Step 1: Instalar paquetes del sistema (pide la clave de sudo)**

```bash
sudo apt-get update && sudo apt-get install -y cmake libeigen3-dev python3.12-venv || sudo apt-get install -y cmake libeigen3-dev
```

Si `python3.12-venv` no existe en la distribución, se usa `uv` en el Step 3.

- [ ] **Step 2: Instalar Rust con rustup (instalador oficial)**

```bash
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal
source "$HOME/.cargo/env" && cargo --version
```

Expected: `cargo 1.x.y`.

- [ ] **Step 3: Crear el venv del benchmark**

```bash
cd ~/projects/signed-kernels-bench
python3 -m venv .venv && .venv/bin/pip install -U pip
.venv/bin/pip install "numba>=0.60" || echo "numba no instala en $(python3 -V)"
```

Si Numba no tiene wheel para la versión de Python del sistema:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
~/.local/bin/uv venv --python 3.12 .venv
```

- [ ] **Step 4: Verificar**

```bash
cmake --version && ls /usr/include/eigen3/Eigen/Core && .venv/bin/python -c "import numba; print(numba.__version__)"
```

Expected: las tres líneas sin error.

---

### Task 1: Paquete Python y formato de grafo

**Files:**
- Create: `pyproject.toml`, `python/skb/__init__.py`, `python/skb/graph.py`
- Test: `tests/test_graph.py`

- [ ] **Step 1: pyproject**

`pyproject.toml`:

```toml
[build-system]
requires = ["setuptools>=69"]
build-backend = "setuptools.build_meta"

[project]
name = "skb"
version = "0.1.0"
description = "Benchmark of signed network cleavage kernels across languages"
license = { text = "MIT" }
requires-python = ">=3.11"
dependencies = [
    "numpy>=2.0",
    "scipy>=1.13",
    "pyarrow>=16",
    "pyyaml>=6.0",
    "numba>=0.60",
    "matplotlib>=3.8",
]

[project.optional-dependencies]
dev = ["pytest>=8.0", "ruff>=0.8"]

[tool.setuptools.packages.find]
where = ["python"]

[tool.pytest.ini_options]
testpaths = ["tests"]
pythonpath = ["python"]
addopts = "-q"

[tool.ruff]
line-length = 100
```

`python/skb/__init__.py`: archivo vacío.

Run: `.venv/bin/pip install -e ".[dev]"`. Expected: `Successfully installed ... skb-0.1.0`.

- [ ] **Step 2: Test que falla**

`tests/test_graph.py`:

```python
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
```

Run: `.venv/bin/pytest tests/test_graph.py`. Expected: FAIL, `ModuleNotFoundError: No module named 'skb.graph'`.

- [ ] **Step 3: Implementación**

`python/skb/graph.py`:

```python
"""Common graph format: undirected simple signed graph with u < v and nodes
0..n-1, written as text so every implementation reads it without Arrow."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow.ipc as ipc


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
```

- [ ] **Step 4: Tests pasan**

Run: `.venv/bin/pytest tests/test_graph.py`. Expected: `3 passed`.

- [ ] **Step 5: Commit**

```bash
git add pyproject.toml python/skb tests/test_graph.py
git commit -m "feat: common signed graph format [IDS-XXX]"
```

---

### Task 2: Submuestras BFS, control plantado y permutación

**Files:**
- Create: `python/skb/samples.py`
- Test: `tests/test_samples.py`

- [ ] **Step 1: Test que falla**

`tests/test_samples.py`:

```python
import numpy as np
import pytest

from skb.graph import canonical, read_tsv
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


def test_bfs_ball_rejects_too_large_target():
    with pytest.raises(ValueError):
        bfs_ball(ring(10), 100, seed=0)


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
    assert read_tsv(path).m == 500
```

Run: `.venv/bin/pytest tests/test_samples.py`. Expected: FAIL, `ModuleNotFoundError: No module named 'skb.samples'`.

- [ ] **Step 2: Implementación**

`python/skb/samples.py`:

```python
"""Subsamples of real networks (BFS balls) and a planted two-camp control,
cached as .tsv under the data directory."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import breadth_first_order

from skb.graph import Graph, canonical, read_arrow, write_tsv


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


def bfs_ball(g: Graph, target_edges: int, seed: int, attempts: int = 20) -> Graph:
    """Nodes in BFS order from a random seed node; the sample is the first
    `target_edges` edges ordered by the later BFS position of their ends, so the
    last layer is cut exactly at the target."""
    rng = np.random.default_rng(seed)
    adj = sp.coo_matrix((np.ones(g.m), (g.u, g.v)), shape=(g.n, g.n)).tocsr()
    for _ in range(attempts):
        start = int(rng.integers(g.n))
        order = breadth_first_order(adj, start, directed=False, return_predecessors=False)
        position = np.full(g.n, -1)
        position[order] = np.arange(len(order))
        reached = (position[g.u] >= 0) & (position[g.v] >= 0)
        if reached.sum() < target_edges:
            continue
        later = np.maximum(position[g.u], position[g.v])
        idx = np.flatnonzero(reached)
        chosen = idx[np.argsort(later[idx], kind="stable")[:target_edges]]
        return canonical(g.u[chosen], g.v[chosen], g.sign[chosen])
    raise ValueError(f"no component with {target_edges} edges after {attempts} seeds")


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
        g = bfs_ball(read_arrow(Path(paper_data) / spec["arrow"]), edges, seed)
    write_tsv(g, path)
    return path
```

- [ ] **Step 3: Tests pasan**

Run: `.venv/bin/pytest tests/test_samples.py`. Expected: `5 passed`.

- [ ] **Step 4: Commit**

```bash
git add python/skb/samples.py tests/test_samples.py
git commit -m "feat: BFS ball subsamples and planted control [IDS-XXX]"
```

---

### Task 3: Grafos de fixtures

**Files:**
- Create: `python/skb/fixtures.py`, `fixtures/graphs/*.tsv` (generados)

- [ ] **Step 1: Generador**

`python/skb/fixtures.py`:

```python
"""Small graphs on which every implementation must match the Julia reference."""

from pathlib import Path

from skb.graph import write_tsv
from skb.samples import permuted, planted

GRAPHS = {
    "planted-250": lambda: planted(250, seed=11),
    "planted-1000": lambda: planted(1000, seed=12),
    "planted-5000": lambda: planted(5000, seed=13),
    "planted-25000": lambda: planted(25000, seed=14),
    "perm-1000": lambda: permuted(planted(1000, seed=12), seed=21),
    "perm-5000": lambda: permuted(planted(5000, seed=13), seed=22),
}


def main(root: Path = Path("fixtures/graphs")) -> None:
    for name, build in GRAPHS.items():
        write_tsv(build(), root / f"{name}.tsv")
        print(f"wrote {root / name}.tsv")


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Generar**

Run: `.venv/bin/python -m skb.fixtures`. Expected: 6 líneas `wrote fixtures/graphs/...`.

- [ ] **Step 3: Commit**

```bash
git add python/skb/fixtures.py fixtures/graphs
git commit -m "feat: fixture graphs [IDS-XXX]"
```

---

### Task 4: Implementación Julia y fixtures de referencia

**Files:**
- Create: `julia/setup.jl`, `julia/common.jl`, `julia/bench.jl`, `julia/export_fixtures.jl`, `fixtures/*.json` (generados)
- Modify: `.gitignore` (agregar `julia/Project.toml` y `julia/Manifest.toml`)

- [ ] **Step 1: Entorno**

`julia/setup.jl`:

```julia
# The benchmark environment develops SignedRoles from the paper repo, at
# SIGNED_PAPER or next to this repo.
using Pkg
Pkg.activate(@__DIR__)
paper = get(ENV, "SIGNED_PAPER", normpath(joinpath(@__DIR__, "..", "..", "signed-networks-cleavages")))
Pkg.develop(path = joinpath(paper, "julia", "SignedRoles"))
Pkg.add("JSON3")
Pkg.instantiate()
println("SignedRoles from ", paper)
```

Agregar al final de `.gitignore`:

```
julia/Project.toml
julia/Manifest.toml
```

Run: `julia julia/setup.jl`. Expected: termina con `SignedRoles from /home/benjamin/projects/signed-networks-cleavages`.

- [ ] **Step 2: Código compartido**

`julia/common.jl`:

```julia
using SignedRoles, SparseArrays, Random, LinearAlgebra, Statistics, JSON3

BLAS.set_num_threads(1)

function read_graph(path)
    open(path) do io
        n, m = parse.(Int, split(readline(io)))
        I = Vector{Int}(undef, m); J = Vector{Int}(undef, m); V = Vector{Float64}(undef, m)
        for k in 1:m
            a, b, s = parse.(Int, split(readline(io)))
            I[k] = a + 1; J[k] = b + 1; V[k] = s
        end
        return sparse(vcat(I, J), vcat(J, I), vcat(V, V), n, n)
    end
end

pcd_params(n) = PCDParams(; k = 2, alpha = 1.0, beta = 1 / n, max_iter = 50)

function random_search(A, rng)
    n = size(A, 1)
    x0 = rand(rng, 0:2, n)
    x, _, _ = pcd_local_search(A, x0, pcd_params(n), _ -> randperm(rng, n))
    return x
end

cl1_replicate(A, rng) = (B = permute_signs(A, rng); antagonism_stats(B, pcd_bipartition(B)).pol_e)

function run_kernel(kernel, A, rng)
    kernel == "permute_signs" && return @elapsed permute_signs(A, rng)
    kernel == "cl1_replicate" && return @elapsed cl1_replicate(A, rng)
    B = permute_signs(A, rng)
    kernel == "leading_eigen" && return @elapsed leading_eigen(B)
    kernel == "pcd_local_search" && return @elapsed random_search(B, rng)
    error("unknown kernel $kernel")
end

function cl1_values(A, reps, seed)
    vals = Vector{Float64}(undef, reps)
    Threads.@threads for r in 1:reps
        vals[r] = cl1_replicate(A, Xoshiro(seed + r))
    end
    return vals
end

function eig_json(A)
    lambda_1, _, u = leading_eigen(A)
    return (value = lambda_1, vector = u)
end
```

- [ ] **Step 3: CLI**

`julia/bench.jl`:

```julia
const T0 = time()
include("common.jl")

const SUB = ARGS[1]
const OPTS = Dict(ARGS[i] => ARGS[i+1] for i in 2:2:length(ARGS)-1)
opt(k) = OPTS["--$k"]
intopt(k) = parse(Int, opt(k))
rss() = Sys.maxrss() / 2^20

const A = read_graph(opt("graph"))

if SUB == "measure"
    kernel, reps, warmup, threads, seed = opt("kernel"), intopt("reps"), intopt("warmup"), intopt("threads"), intopt("seed")
    for w in 1:warmup
        run_kernel(kernel, A, Xoshiro(seed + 1_000_000 + w))
    end
    println("startup,", time() - T0)
    if threads == 1
        for r in 1:reps
            t = run_kernel(kernel, A, Xoshiro(seed + r))
            println(kernel, ",1,", r, ",", t, ",", rss())
        end
    else
        wall = @elapsed Threads.@threads for r in 1:reps
            run_kernel(kernel, A, Xoshiro(seed + r))
        end
        println(kernel, ",", threads, ",-1,", wall / reps, ",", rss())
    end
elseif SUB == "eig"
    print(JSON3.write(eig_json(A)))
elseif SUB == "pcd-replay"
    fx = JSON3.read(read(opt("fixture"), String))
    orders = [Int.(o) .+ 1 for o in fx.pcd.orders]
    x, f, _ = pcd_local_search(A, Int.(fx.pcd.x0), pcd_params(size(A, 1)), it -> orders[it])
    print(JSON3.write((x = x, objective = f)))
elseif SUB == "cl1-stats"
    vals = cl1_values(A, intopt("reps"), intopt("seed"))
    print(JSON3.write((mean = mean(vals), sd = std(vals), reps = length(vals))))
else
    error("unknown subcommand $SUB")
end
```

Run: `julia --project=julia julia/bench.jl measure --graph fixtures/graphs/planted-1000.tsv --kernel cl1_replicate --reps 3 --warmup 1 --threads 1 --seed 1`.

Expected: una línea `startup,<s>` y tres líneas `cl1_replicate,1,<r>,<s>,<mb>`.

- [ ] **Step 4: Exportar fixtures**

`julia/export_fixtures.jl`:

```julia
# Reference outputs every implementation must reproduce (tests/test_parity.py).
include("common.jl")

const ROOT = joinpath(@__DIR__, "..", "fixtures")

for file in sort(readdir(joinpath(ROOT, "graphs")))
    endswith(file, ".tsv") || continue
    name = replace(file, ".tsv" => "")
    A = read_graph(joinpath(ROOT, "graphs", file))
    n = size(A, 1)
    lambda_1, lambda_2, u = leading_eigen(A)
    (lambda_1 - lambda_2) / abs(lambda_1) > 1e-3 || error("$name: eigengap too small for a stable fixture")
    rng = Xoshiro(1)
    x0 = rand(rng, 0:2, n)
    orders = [randperm(rng, n) for _ in 1:50]
    x, f, _ = pcd_local_search(A, x0, pcd_params(n), it -> orders[it])
    vals = cl1_values(A, 200, 7)
    out = (graph = "graphs/$file",
           eig = (value = lambda_1, vector = u),
           pcd = (x0 = x0, orders = [o .- 1 for o in orders], x = x, objective = f),
           cl1 = (mean = mean(vals), sd = std(vals), reps = 200, seed = 7))
    write(joinpath(ROOT, "$name.json"), JSON3.write(out))
    println("wrote $name.json (lambda_1 = $lambda_1, gap = $(lambda_1 - lambda_2))")
end
```

Run: `julia --project=julia -t 4 julia/export_fixtures.jl`. Expected: 6 líneas `wrote ...json`. Si alguna falla por la brecha espectral, se cambia la semilla de ese grafo en `python/skb/fixtures.py`, se regenera (Task 3, Step 2) y se repite.

- [ ] **Step 5: Commit**

```bash
git add .gitignore julia fixtures/*.json
git commit -m "feat: Julia implementation and reference fixtures [IDS-XXX]"
```

---

### Task 5: Registro de implementaciones y llamadas

**Files:**
- Create: `python/skb/impls.py`
- Test: `tests/test_runner.py` (primera parte)

- [ ] **Step 1: Test que falla**

`tests/test_runner.py`:

```python
import pytest

from skb.impls import IMPLS, available, command, parse_measure


def test_command_inserts_threads_for_julia():
    cmd = command("julia", ["measure", "--threads", "4"], threads=4)
    assert cmd[:4] == ["julia", "--project=julia", "-t", "4"]
    assert cmd[-3:] == ["measure", "--threads", "4"]


def test_parse_measure():
    out = "startup,1.5\ncl1_replicate,1,1,0.25,40.0\ncl1_replicate,1,2,0.5,41.0\n"
    startup, rows = parse_measure(out)
    assert startup == 1.5
    assert rows == [
        {"kernel": "cl1_replicate", "threads": 1, "rep": 1, "seconds": 0.25, "peak_rss_mb": 40.0},
        {"kernel": "cl1_replicate", "threads": 1, "rep": 2, "seconds": 0.5, "peak_rss_mb": 41.0},
    ]


def test_parse_measure_requires_startup():
    with pytest.raises(ValueError):
        parse_measure("cl1_replicate,1,1,0.25,40.0\n")


def test_registry_lists_four_impls():
    assert set(IMPLS) == {"julia", "rust", "cpp", "numba"}
    assert isinstance(available(), list)
```

Run: `.venv/bin/pytest tests/test_runner.py`. Expected: FAIL, `No module named 'skb.impls'`.

- [ ] **Step 2: Implementación**

`python/skb/impls.py`:

```python
"""How to run each implementation. All share the subcommands documented in
the plan (measure, eig, pcd-replay, cl1-stats)."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

IMPLS = {
    "julia": ["julia", "--project=julia", "-t", "{threads}", "julia/bench.jl"],
    "rust": ["rust/target/release/skb"],
    "cpp": ["cpp/build/skb"],
    "numba": [sys.executable, "-m", "skb.numba_impl"],
}


def command(impl: str, args: list[str], threads: int = 1) -> list[str]:
    return [part.replace("{threads}", str(threads)) for part in IMPLS[impl]] + args


def available() -> list[str]:
    found = []
    for impl, cmd in IMPLS.items():
        exe = cmd[0]
        if impl == "numba" or shutil.which(exe) or (ROOT / exe).exists():
            found.append(impl)
    return found


def call(impl: str, args: list[str], threads: int = 1, timeout: float | None = None) -> str:
    result = subprocess.run(command(impl, args, threads), cwd=ROOT, capture_output=True,
                            text=True, timeout=timeout)
    if result.returncode != 0:
        raise RuntimeError(f"{impl} {' '.join(args)} failed:\n{result.stderr}")
    return result.stdout


def call_json(impl: str, args: list[str], threads: int = 1) -> dict:
    return json.loads(call(impl, args, threads))


def parse_measure(stdout: str) -> tuple[float, list[dict]]:
    startup = None
    rows = []
    for line in stdout.strip().splitlines():
        parts = line.strip().split(",")
        if parts[0] == "startup":
            startup = float(parts[1])
            continue
        kernel, threads, rep, seconds, rss = parts
        rows.append({"kernel": kernel, "threads": int(threads), "rep": int(rep),
                     "seconds": float(seconds), "peak_rss_mb": float(rss)})
    if startup is None:
        raise ValueError("measure output has no startup line")
    return startup, rows
```

- [ ] **Step 3: Tests pasan**

Run: `.venv/bin/pytest tests/test_runner.py`. Expected: `4 passed`.

- [ ] **Step 4: Commit**

```bash
git add python/skb/impls.py tests/test_runner.py
git commit -m "feat: implementation registry and output parsing [IDS-XXX]"
```

---

### Task 6: Tests de paridad (contra Julia, que debe pasarlos)

**Files:**
- Create: `tests/test_parity.py`

- [ ] **Step 1: Tests**

`tests/test_parity.py`:

```python
"""Every implementation must reproduce the Julia reference in fixtures/."""

import json
import math
from pathlib import Path

import numpy as np
import pytest

from skb.impls import ROOT, available, call_json

FIXTURES = sorted((ROOT / "fixtures").glob("*.json"))
IMPLS = available()


def load(path: Path) -> dict:
    return json.loads(path.read_text())


@pytest.fixture(params=IMPLS)
def impl(request):
    return request.param


@pytest.mark.parametrize("fixture", FIXTURES, ids=lambda p: p.stem)
def test_eig(impl, fixture):
    ref = load(fixture)
    out = call_json(impl, ["eig", "--graph", str(ROOT / "fixtures" / ref["graph"])])
    assert abs(out["value"] - ref["eig"]["value"]) <= 1e-8 * abs(ref["eig"]["value"])
    diff = np.asarray(out["vector"]) - np.asarray(ref["eig"]["vector"])
    assert np.linalg.norm(diff) <= 1e-6


@pytest.mark.parametrize("fixture", FIXTURES, ids=lambda p: p.stem)
def test_pcd_replay(impl, fixture):
    ref = load(fixture)
    out = call_json(impl, ["pcd-replay", "--graph", str(ROOT / "fixtures" / ref["graph"]),
                           "--fixture", str(fixture)])
    assert out["x"] == ref["pcd"]["x"]
    assert math.isclose(out["objective"], ref["pcd"]["objective"], rel_tol=1e-9, abs_tol=1e-9)


@pytest.mark.parametrize("fixture", FIXTURES, ids=lambda p: p.stem)
def test_cl1_distribution(impl, fixture):
    ref = load(fixture)["cl1"]
    out = call_json(impl, ["cl1-stats", "--graph", str(ROOT / "fixtures" / load(fixture)["graph"]),
                           "--reps", str(ref["reps"]), "--seed", "99", "--threads", "1"])
    se = math.sqrt(ref["sd"] ** 2 / ref["reps"] + out["sd"] ** 2 / out["reps"])
    assert abs(out["mean"] - ref["mean"]) < 3 * se + 1e-12
```

- [ ] **Step 2: Correr con Julia**

Run: `.venv/bin/pytest tests/test_parity.py -k julia`. Expected: `18 passed`. Julia es la referencia, así que esto valida el arnés, no la implementación.

- [ ] **Step 3: Commit**

```bash
git add tests/test_parity.py
git commit -m "test: parity against the Julia reference [IDS-XXX]"
```

---

### Task 7: Implementación Numba

**Files:**
- Create: `python/skb/numba_impl.py`
- Test: `tests/test_numba.py`

- [ ] **Step 1: Test que falla**

`tests/test_numba.py`:

```python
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
```

Run: `.venv/bin/pytest tests/test_numba.py`. Expected: FAIL, `No module named 'skb.numba_impl'`.

- [ ] **Step 2: Implementación**

`python/skb/numba_impl.py`:

```python
"""Numba implementation: PCD and CSR construction compiled with Numba, the
leading eigenpair with ARPACK (scipy eigsh)."""

import time

T0 = time.perf_counter()

import argparse  # noqa: E402
import json  # noqa: E402
import resource  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402

import numpy as np  # noqa: E402
import scipy.sparse as sp  # noqa: E402
from numba import njit  # noqa: E402
from scipy.sparse.linalg import eigsh  # noqa: E402

from skb.graph import read_tsv  # noqa: E402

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


def leading(csr, n):
    A = sp.csr_matrix((csr[2], csr[1], csr[0]), shape=(n, n))
    vals, vecs = eigsh(A, k=1, which="LA", v0=np.full(n, 1 / np.sqrt(n)), tol=1e-10,
                       ncv=min(n, 60))
    u = vecs[:, 0] / np.linalg.norm(vecs[:, 0])
    if u[np.argmax(np.abs(u))] < 0:
        u = -u
    return float(vals[0]), u


class Kernels:
    def __init__(self, g):
        self.g = g
        self.beta = 1 / g.n

    def permute(self, seed):
        return build_csr(self.g.n, self.g.u, self.g.v, shuffled(self.g.sign, seed))

    def random_search(self, csr, seed):
        rng = np.random.default_rng(seed)
        x0 = rng.integers(0, 3, self.g.n)
        return pcd_search(*csr, x0, NO_ORDERS, seed, 1.0, self.beta, 50)

    def cl1_replicate(self, seed):
        csr = self.permute(seed)
        _, u = leading(csr, self.g.n)
        candidates = [self.random_search(csr, seed * 7 + r) for r in range(1, 6)]
        init = np.where(u >= 0, 1, 2).astype(np.int64)
        candidates.append(pcd_search(*csr, init, NO_ORDERS, seed * 7 + 6, 1.0, self.beta, 50))
        scores = [objective(csr, x, 1.0, self.beta) for x in candidates]
        return pol_e(csr, candidates[int(np.argmax(scores))])

    def run(self, kernel, seed):
        if kernel == "permute_signs":
            t = time.perf_counter()
            self.permute(seed)
            return time.perf_counter() - t
        if kernel == "cl1_replicate":
            t = time.perf_counter()
            self.cl1_replicate(seed)
            return time.perf_counter() - t
        csr = self.permute(seed)
        t = time.perf_counter()
        if kernel == "leading_eigen":
            leading(csr, self.g.n)
        elif kernel == "pcd_local_search":
            self.random_search(csr, seed)
        else:
            raise SystemExit(f"unknown kernel {kernel}")
        return time.perf_counter() - t


_WORKER = None


def _init(path, kernel):
    global _WORKER
    _WORKER = Kernels(read_tsv(path))
    _WORKER.run(kernel, 10**9)


def _run(args):
    kernel, seed = args
    return _WORKER.run(kernel, seed)


def _cl1(seed):
    return _WORKER.cl1_replicate(seed)


def rss_mb():
    own = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    children = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    return max(own, children) / 1024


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
        for w in range(a.warmup):
            k.run(a.kernel, 1_000_000 + a.seed + w)
        print(f"startup,{time.perf_counter() - T0}")
        if a.threads == 1:
            for r in range(1, a.reps + 1):
                print(f"{a.kernel},1,{r},{k.run(a.kernel, a.seed + r)},{rss_mb()}")
        else:
            with ProcessPoolExecutor(a.threads, initializer=_init, initargs=(a.graph, a.kernel)) as pool:
                list(pool.map(_run, [(a.kernel, 10**9 + i) for i in range(a.threads)]))
                t = time.perf_counter()
                list(pool.map(_run, [(a.kernel, a.seed + r) for r in range(1, a.reps + 1)]))
                wall = time.perf_counter() - t
            print(f"{a.kernel},{a.threads},-1,{wall / a.reps},{rss_mb()}")
    elif a.sub == "eig":
        value, u = leading(build_csr(g.n, g.u, g.v, g.sign), g.n)
        print(json.dumps({"value": value, "vector": u.tolist()}))
    elif a.sub == "pcd-replay":
        fx = json.load(open(a.fixture))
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
```

- [ ] **Step 3: Tests unitarios pasan**

Run: `.venv/bin/pytest tests/test_numba.py`. Expected: `2 passed`.

- [ ] **Step 4: Paridad**

Run: `.venv/bin/pytest tests/test_parity.py -k numba`. Expected: `18 passed`.

Si falla `test_pcd_replay`, se compara el primer barrido con el de Julia. Las causas probables son el desempate de ganancias (debe ganar el primer máximo, con `>` estricto) o el umbral 1e-12. El algoritmo no se cambia para que pase: se corrige la diferencia con la referencia.

- [ ] **Step 5: Commit**

```bash
git add python/skb/numba_impl.py tests/test_numba.py
git commit -m "feat: Numba implementation [IDS-XXX]"
```

---

### Task 8: Implementación Rust

**Files:**
- Create: `rust/Cargo.toml`, `rust/src/main.rs`, `rust/src/graph.rs`, `rust/src/eig.rs`, `rust/src/pcd.rs`
- Modify: `.gitignore` (ya ignora `target/`)

- [ ] **Step 1: Cargo**

`rust/Cargo.toml`:

```toml
[package]
name = "skb"
version = "0.1.0"
edition = "2021"
license = "MIT"

[dependencies]
rand = "0.8"
rand_xoshiro = "0.6"
rayon = "1.10"
nalgebra = "0.33"
serde_json = "1"
libc = "0.2"

[profile.release]
codegen-units = 1
lto = "thin"
```

- [ ] **Step 2: Grafo**

`rust/src/graph.rs`:

```rust
use rand::seq::SliceRandom;
use rand_xoshiro::Xoshiro256PlusPlus;
use std::io::{BufRead, BufReader};

pub struct Graph {
    pub n: usize,
    pub u: Vec<usize>,
    pub v: Vec<usize>,
    pub sign: Vec<i8>,
}

pub struct Csr {
    pub n: usize,
    pub indptr: Vec<usize>,
    pub indices: Vec<usize>,
    pub data: Vec<f64>,
}

pub fn read_tsv(path: &str) -> Graph {
    let file = std::fs::File::open(path).expect("graph file");
    let mut lines = BufReader::new(file).lines();
    let head = lines.next().unwrap().unwrap();
    let mut it = head.split_whitespace().map(|x| x.parse::<usize>().unwrap());
    let (n, m) = (it.next().unwrap(), it.next().unwrap());
    let (mut u, mut v, mut sign) = (Vec::with_capacity(m), Vec::with_capacity(m), Vec::with_capacity(m));
    for line in lines.take(m) {
        let line = line.unwrap();
        let mut p = line.split_whitespace();
        u.push(p.next().unwrap().parse().unwrap());
        v.push(p.next().unwrap().parse().unwrap());
        sign.push(p.next().unwrap().parse().unwrap());
    }
    Graph { n, u, v, sign }
}

pub fn build_csr(n: usize, u: &[usize], v: &[usize], s: &[i8]) -> Csr {
    let m = u.len();
    let mut indptr = vec![0usize; n + 1];
    for k in 0..m {
        indptr[u[k] + 1] += 1;
        indptr[v[k] + 1] += 1;
    }
    for i in 0..n {
        indptr[i + 1] += indptr[i];
    }
    let mut fill = indptr[..n].to_vec();
    let mut indices = vec![0usize; 2 * m];
    let mut data = vec![0f64; 2 * m];
    for k in 0..m {
        let (a, b, x) = (u[k], v[k], s[k] as f64);
        indices[fill[a]] = b;
        data[fill[a]] = x;
        fill[a] += 1;
        indices[fill[b]] = a;
        data[fill[b]] = x;
        fill[b] += 1;
    }
    Csr { n, indptr, indices, data }
}

impl Graph {
    pub fn csr(&self) -> Csr {
        build_csr(self.n, &self.u, &self.v, &self.sign)
    }

    pub fn permuted_csr(&self, rng: &mut Xoshiro256PlusPlus) -> Csr {
        let mut s = self.sign.clone();
        s.shuffle(rng);
        build_csr(self.n, &self.u, &self.v, &s)
    }
}

impl Csr {
    pub fn matvec(&self, x: &[f64], y: &mut [f64]) {
        for i in 0..self.n {
            let mut acc = 0.0;
            for p in self.indptr[i]..self.indptr[i + 1] {
                acc += self.data[p] * x[self.indices[p]];
            }
            y[i] = acc;
        }
    }
}
```

- [ ] **Step 3: Vector propio líder (Lanczos con reinicio explícito)**

`rust/src/eig.rs`:

```rust
use crate::graph::Csr;
use nalgebra::{DMatrix, SymmetricEigen};

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn normalize(x: &mut [f64]) {
    let s = dot(x, x).sqrt();
    x.iter_mut().for_each(|v| *v /= s);
}

/// Largest algebraic eigenpair. Lanczos with full reorthogonalization in
/// blocks of up to 60 vectors, restarted from the Ritz vector until the
/// residual is below 1e-10 (the tolerance of the Julia reference).
pub fn leading_eigen(a: &Csr) -> (f64, Vec<f64>) {
    let n = a.n;
    let block = n.min(60);
    let mut start = vec![1.0 / (n as f64).sqrt(); n];
    for _ in 0..2000 {
        let mut basis: Vec<Vec<f64>> = Vec::with_capacity(block);
        let (mut alpha, mut beta) = (Vec::with_capacity(block), Vec::with_capacity(block));
        let mut q = start.clone();
        normalize(&mut q);
        let mut w = vec![0.0; n];
        let mut last_beta = 0.0;
        for j in 0..block {
            a.matvec(&q, &mut w);
            alpha.push(dot(&w, &q));
            basis.push(q.clone());
            for _ in 0..2 {
                for b in &basis {
                    let c = dot(&w, b);
                    w.iter_mut().zip(b).for_each(|(x, y)| *x -= c * y);
                }
            }
            last_beta = dot(&w, &w).sqrt();
            if last_beta < 1e-14 || j + 1 == block {
                break;
            }
            beta.push(last_beta);
            q = w.iter().map(|x| x / last_beta).collect();
        }
        let k = alpha.len();
        let mut t = DMatrix::zeros(k, k);
        for i in 0..k {
            t[(i, i)] = alpha[i];
            if i + 1 < k {
                t[(i, i + 1)] = beta[i];
                t[(i + 1, i)] = beta[i];
            }
        }
        let eig = SymmetricEigen::new(t);
        let (idx, theta) = eig.eigenvalues.iter().enumerate()
            .fold((0, f64::NEG_INFINITY), |acc, (i, &v)| if v > acc.1 { (i, v) } else { acc });
        let y = eig.eigenvectors.column(idx);
        let mut x = vec![0.0; n];
        for (i, b) in basis.iter().enumerate() {
            x.iter_mut().zip(b).for_each(|(xv, bv)| *xv += y[i] * bv);
        }
        normalize(&mut x);
        let residual = (last_beta * y[k - 1]).abs();
        if residual <= 1e-10 || last_beta < 1e-14 || k == n {
            let imax = x.iter().enumerate()
                .fold((0, 0.0f64), |acc, (i, v)| if v.abs() > acc.1 { (i, v.abs()) } else { acc }).0;
            if x[imax] < 0.0 {
                x.iter_mut().for_each(|v| *v = -*v);
            }
            return (theta, x);
        }
        start = x;
    }
    panic!("lanczos did not converge");
}
```

- [ ] **Step 4: PCD**

`rust/src/pcd.rs`:

```rust
use crate::graph::Csr;
use rand::seq::SliceRandom;
use rand::Rng;
use rand_xoshiro::Xoshiro256PlusPlus;

pub enum Orders<'a> {
    Replay(&'a [Vec<usize>]),
    Random(&'a mut Xoshiro256PlusPlus),
}

pub fn search(a: &Csr, x0: &[u8], mut orders: Orders, alpha: f64, beta: f64, max_iter: usize) -> Vec<u8> {
    let n = a.n;
    let mut x = x0.to_vec();
    let mut m = vec![[0.0f64; 3]; n];
    let mut sizes = [0.0f64; 3];
    for j in 0..n {
        if x[j] == 0 {
            continue;
        }
        sizes[x[j] as usize] += 1.0;
        for p in a.indptr[j]..a.indptr[j + 1] {
            m[a.indices[p]][x[j] as usize] += a.data[p];
        }
    }
    let mut order: Vec<usize> = (0..n).collect();
    for it in 0..max_iter {
        let visit: &[usize] = match &mut orders {
            Orders::Replay(o) => &o[it],
            Orders::Random(rng) => {
                order.shuffle(&mut **rng);
                &order
            }
        };
        let mut changed = false;
        for &i in visit {
            let orig = x[i] as usize;
            let eta = m[i][1] + m[i][2];
            let mut gains = [0.0f64; 3];
            for c in 1..3 {
                let sc = sizes[c] - if orig == c { 1.0 } else { 0.0 };
                gains[c] = (1.0 + alpha) * m[i][c] - alpha * eta - beta * (2.0 * sc + 1.0);
            }
            let mut best = 0;
            for c in 1..3 {
                if gains[c] > gains[best] {
                    best = c;
                }
            }
            if best != orig && gains[best] > gains[orig] + 1e-12 {
                for p in a.indptr[i]..a.indptr[i + 1] {
                    if orig > 0 {
                        m[a.indices[p]][orig] -= a.data[p];
                    }
                    if best > 0 {
                        m[a.indices[p]][best] += a.data[p];
                    }
                }
                if orig > 0 {
                    sizes[orig] -= 1.0;
                }
                if best > 0 {
                    sizes[best] += 1.0;
                }
                x[i] = best as u8;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    x
}

pub fn random_start(n: usize, rng: &mut Xoshiro256PlusPlus) -> Vec<u8> {
    (0..n).map(|_| rng.gen_range(0..3u8)).collect()
}

pub fn counts(a: &Csr, x: &[u8]) -> (f64, f64, f64, f64) {
    let (mut ip, mut in_, mut ep, mut en) = (0.0, 0.0, 0.0, 0.0);
    for j in 0..a.n {
        for p in a.indptr[j]..a.indptr[j + 1] {
            let i = a.indices[p];
            if i < j && x[i] != 0 && x[j] != 0 {
                let w = a.data[p];
                if x[i] == x[j] {
                    if w > 0.0 { ip += w } else { in_ -= w }
                } else if w < 0.0 {
                    en -= w
                } else {
                    ep += w
                }
            }
        }
    }
    (ip, in_, ep, en)
}

pub fn objective(a: &Csr, x: &[u8], alpha: f64, beta: f64) -> f64 {
    let (ip, in_, ep, en) = counts(a, x);
    let s1 = x.iter().filter(|&&v| v == 1).count() as f64;
    let s2 = x.iter().filter(|&&v| v == 2).count() as f64;
    (ip - in_) + alpha * (en - ep) - beta * (s1 * s1 + s2 * s2)
}

pub fn pol_e(a: &Csr, x: &[u8]) -> f64 {
    let (ip, in_, ep, en) = counts(a, x);
    let total = ip + in_ + ep + en;
    if total == 0.0 { f64::NAN } else { (ip + en - in_ - ep) / total }
}
```

- [ ] **Step 5: CLI y kernels**

`rust/src/main.rs`:

```rust
mod eig;
mod graph;
mod pcd;

use graph::{Csr, Graph};
use pcd::Orders;
use rand::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus;
use rayon::prelude::*;
use std::collections::HashMap;
use std::time::Instant;

fn rng(seed: u64) -> Xoshiro256PlusPlus {
    Xoshiro256PlusPlus::seed_from_u64(seed)
}

fn rss_mb() -> f64 {
    let mut usage: libc::rusage = unsafe { std::mem::zeroed() };
    unsafe { libc::getrusage(libc::RUSAGE_SELF, &mut usage) };
    usage.ru_maxrss as f64 / 1024.0
}

fn random_search(a: &Csr, r: &mut Xoshiro256PlusPlus) -> Vec<u8> {
    let x0 = pcd::random_start(a.n, r);
    pcd::search(a, &x0, Orders::Random(r), 1.0, 1.0 / a.n as f64, 50)
}

fn cl1_replicate(g: &Graph, seed: u64) -> f64 {
    let mut r = rng(seed);
    let a = g.permuted_csr(&mut r);
    let (_, u) = eig::leading_eigen(&a);
    let beta = 1.0 / a.n as f64;
    let mut best: Option<(f64, Vec<u8>)> = None;
    let mut consider = |x: Vec<u8>| {
        let f = pcd::objective(&a, &x, 1.0, beta);
        if best.as_ref().map_or(true, |(bf, _)| f > *bf) {
            best = Some((f, x));
        }
    };
    for _ in 0..5 {
        consider(random_search(&a, &mut r));
    }
    let init: Vec<u8> = u.iter().map(|&v| if v >= 0.0 { 1 } else { 2 }).collect();
    consider(pcd::search(&a, &init, Orders::Random(&mut r), 1.0, beta, 50));
    pcd::pol_e(&a, &best.unwrap().1)
}

fn run_kernel(kernel: &str, g: &Graph, seed: u64) -> f64 {
    let mut r = rng(seed);
    match kernel {
        "permute_signs" => {
            let t = Instant::now();
            let _ = g.permuted_csr(&mut r);
            t.elapsed().as_secs_f64()
        }
        "cl1_replicate" => {
            let t = Instant::now();
            let _ = cl1_replicate(g, seed);
            t.elapsed().as_secs_f64()
        }
        "leading_eigen" => {
            let a = g.permuted_csr(&mut r);
            let t = Instant::now();
            let _ = eig::leading_eigen(&a);
            t.elapsed().as_secs_f64()
        }
        "pcd_local_search" => {
            let a = g.permuted_csr(&mut r);
            let t = Instant::now();
            let _ = random_search(&a, &mut r);
            t.elapsed().as_secs_f64()
        }
        other => panic!("unknown kernel {other}"),
    }
}

fn main() {
    let t0 = Instant::now();
    let args: Vec<String> = std::env::args().collect();
    let sub = args[1].as_str();
    let opts: HashMap<&str, &str> = args[2..].chunks(2)
        .map(|c| (c[0].trim_start_matches("--"), c[1].as_str())).collect();
    let int = |k: &str| opts[k].parse::<u64>().unwrap();
    let g = graph::read_tsv(opts["graph"]);
    match sub {
        "measure" => {
            let (kernel, reps, warmup, threads, seed) =
                (opts["kernel"], int("reps"), int("warmup"), int("threads") as usize, int("seed"));
            for w in 0..warmup {
                run_kernel(kernel, &g, 1_000_000 + seed + w);
            }
            println!("startup,{}", t0.elapsed().as_secs_f64());
            if threads == 1 {
                for r in 1..=reps {
                    println!("{kernel},1,{r},{},{}", run_kernel(kernel, &g, seed + r), rss_mb());
                }
            } else {
                let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
                let t = Instant::now();
                pool.install(|| (1..=reps).into_par_iter().for_each(|r| { run_kernel(kernel, &g, seed + r); }));
                println!("{kernel},{threads},-1,{},{}", t.elapsed().as_secs_f64() / reps as f64, rss_mb());
            }
        }
        "eig" => {
            let (value, vector) = eig::leading_eigen(&g.csr());
            println!("{}", serde_json::json!({"value": value, "vector": vector}));
        }
        "pcd-replay" => {
            let fx: serde_json::Value =
                serde_json::from_str(&std::fs::read_to_string(opts["fixture"]).unwrap()).unwrap();
            let x0: Vec<u8> = fx["pcd"]["x0"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u8).collect();
            let orders: Vec<Vec<usize>> = fx["pcd"]["orders"].as_array().unwrap().iter()
                .map(|o| o.as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as usize).collect())
                .collect();
            let a = g.csr();
            let beta = 1.0 / a.n as f64;
            let x = pcd::search(&a, &x0, Orders::Replay(&orders), 1.0, beta, 50);
            let f = pcd::objective(&a, &x, 1.0, beta);
            println!("{}", serde_json::json!({"x": x, "objective": f}));
        }
        "cl1-stats" => {
            let (reps, seed, threads) = (int("reps"), int("seed"), int("threads") as usize);
            let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
            let vals: Vec<f64> = pool.install(|| (1..=reps).into_par_iter().map(|r| cl1_replicate(&g, seed + r)).collect());
            let mean = vals.iter().sum::<f64>() / vals.len() as f64;
            let sd = (vals.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (vals.len() as f64 - 1.0)).sqrt();
            println!("{}", serde_json::json!({"mean": mean, "sd": sd, "reps": reps}));
        }
        other => panic!("unknown subcommand {other}"),
    }
}
```

- [ ] **Step 6: Compilar**

Run: `cd rust && RUSTFLAGS="-C target-cpu=native" cargo build --release && cd ..`. Expected: `Finished release`.

- [ ] **Step 7: Paridad**

Run: `.venv/bin/pytest tests/test_parity.py -k rust`. Expected: `18 passed`.

Si falla `test_eig` en un grafo permutado, el reinicio explícito puede estar convergiendo lento o al par equivocado. Se revisa que el residuo use el último `beta` y la última componente de `y`. La tolerancia no se afloja.

- [ ] **Step 8: Commit**

```bash
git add rust/Cargo.toml rust/Cargo.lock rust/src
git commit -m "feat: Rust implementation [IDS-XXX]"
```

---

### Task 9: Implementación C++

**Files:**
- Create: `cpp/CMakeLists.txt`, `cpp/src/main.cpp`

- [ ] **Step 1: CMake**

`cpp/CMakeLists.txt`:

```cmake
cmake_minimum_required(VERSION 3.20)
project(skb CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

include(FetchContent)
find_package(Eigen3 3.3 REQUIRED NO_MODULE)
find_package(OpenMP REQUIRED)
FetchContent_Declare(spectra GIT_REPOSITORY https://github.com/yixuan/spectra.git GIT_TAG v1.1.0)
FetchContent_Declare(json URL https://github.com/nlohmann/json/releases/download/v3.11.3/json.tar.xz)
FetchContent_MakeAvailable(json)
FetchContent_GetProperties(spectra)
if(NOT spectra_POPULATED)
  FetchContent_Populate(spectra)
endif()

add_executable(skb src/main.cpp)
target_include_directories(skb PRIVATE ${spectra_SOURCE_DIR}/include)
target_link_libraries(skb PRIVATE Eigen3::Eigen OpenMP::OpenMP_CXX nlohmann_json::nlohmann_json)
target_compile_options(skb PRIVATE -O3 -march=native)
```

- [ ] **Step 2: Código**

`cpp/src/main.cpp`:

```cpp
#include <Spectra/SymEigsSolver.h>
#include <nlohmann/json.hpp>
#include <omp.h>
#include <sys/resource.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iostream>
#include <map>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using Clock = std::chrono::steady_clock;
using Rng = std::mt19937_64;

struct Graph {
  long n = 0;
  std::vector<long> u, v;
  std::vector<int> sign;
};

struct Csr {
  long n = 0;
  std::vector<long> indptr, indices;
  std::vector<double> data;
  void matvec(const double* x, double* y) const {
    for (long i = 0; i < n; ++i) {
      double acc = 0;
      for (long p = indptr[i]; p < indptr[i + 1]; ++p) acc += data[p] * x[indices[p]];
      y[i] = acc;
    }
  }
};

struct CsrOp {
  using Scalar = double;
  const Csr& a;
  Eigen::Index rows() const { return a.n; }
  Eigen::Index cols() const { return a.n; }
  void perform_op(const double* x, double* y) const { a.matvec(x, y); }
};

Graph read_tsv(const std::string& path) {
  std::ifstream in(path);
  if (!in) throw std::runtime_error("cannot open " + path);
  Graph g;
  long m;
  in >> g.n >> m;
  g.u.resize(m); g.v.resize(m); g.sign.resize(m);
  for (long k = 0; k < m; ++k) in >> g.u[k] >> g.v[k] >> g.sign[k];
  return g;
}

Csr build_csr(long n, const std::vector<long>& u, const std::vector<long>& v, const std::vector<int>& s) {
  long m = u.size();
  Csr a;
  a.n = n;
  a.indptr.assign(n + 1, 0);
  for (long k = 0; k < m; ++k) { a.indptr[u[k] + 1]++; a.indptr[v[k] + 1]++; }
  for (long i = 0; i < n; ++i) a.indptr[i + 1] += a.indptr[i];
  std::vector<long> fill(a.indptr.begin(), a.indptr.end() - 1);
  a.indices.resize(2 * m); a.data.resize(2 * m);
  for (long k = 0; k < m; ++k) {
    long x = u[k], y = v[k];
    a.indices[fill[x]] = y; a.data[fill[x]++] = s[k];
    a.indices[fill[y]] = x; a.data[fill[y]++] = s[k];
  }
  return a;
}

Csr permuted_csr(const Graph& g, Rng& rng) {
  std::vector<int> s = g.sign;
  std::shuffle(s.begin(), s.end(), rng);
  return build_csr(g.n, g.u, g.v, s);
}

std::pair<double, std::vector<double>> leading_eigen(const Csr& a) {
  CsrOp op{a};
  Spectra::SymEigsSolver<CsrOp> eigs(op, 1, std::min<long>(a.n, 60));
  Eigen::VectorXd init = Eigen::VectorXd::Constant(a.n, 1.0 / std::sqrt(double(a.n)));
  eigs.init(init.data());
  eigs.compute(Spectra::SortRule::LargestAlge, 1000, 1e-10);
  if (eigs.info() != Spectra::CompInfo::Successful) throw std::runtime_error("spectra did not converge");
  Eigen::VectorXd u = eigs.eigenvectors().col(0);
  u.normalize();
  Eigen::Index imax;
  u.cwiseAbs().maxCoeff(&imax);
  if (u[imax] < 0) u = -u;
  return {eigs.eigenvalues()[0], std::vector<double>(u.data(), u.data() + u.size())};
}

std::vector<int> pcd_search(const Csr& a, std::vector<int> x, const std::vector<std::vector<long>>* replay,
                            Rng* rng, double alpha, double beta, int max_iter) {
  long n = a.n;
  std::vector<double> M(3 * n, 0.0);
  double sizes[3] = {0, 0, 0};
  for (long j = 0; j < n; ++j) {
    if (x[j] == 0) continue;
    sizes[x[j]] += 1;
    for (long p = a.indptr[j]; p < a.indptr[j + 1]; ++p) M[3 * a.indices[p] + x[j]] += a.data[p];
  }
  std::vector<long> order(n);
  for (long i = 0; i < n; ++i) order[i] = i;
  for (int it = 0; it < max_iter; ++it) {
    if (!replay) std::shuffle(order.begin(), order.end(), *rng);
    const std::vector<long>& visit = replay ? (*replay)[it] : order;
    bool changed = false;
    for (long i : visit) {
      int orig = x[i];
      double eta = M[3 * i + 1] + M[3 * i + 2];
      double gains[3] = {0, 0, 0};
      for (int c = 1; c < 3; ++c) {
        double sc = sizes[c] - (orig == c ? 1 : 0);
        gains[c] = (1 + alpha) * M[3 * i + c] - alpha * eta - beta * (2 * sc + 1);
      }
      int best = 0;
      for (int c = 1; c < 3; ++c) if (gains[c] > gains[best]) best = c;
      if (best != orig && gains[best] > gains[orig] + 1e-12) {
        for (long p = a.indptr[i]; p < a.indptr[i + 1]; ++p) {
          if (orig > 0) M[3 * a.indices[p] + orig] -= a.data[p];
          if (best > 0) M[3 * a.indices[p] + best] += a.data[p];
        }
        if (orig > 0) sizes[orig] -= 1;
        if (best > 0) sizes[best] += 1;
        x[i] = best;
        changed = true;
      }
    }
    if (!changed) break;
  }
  return x;
}

void counts(const Csr& a, const std::vector<int>& x, double c[4]) {
  c[0] = c[1] = c[2] = c[3] = 0;
  for (long j = 0; j < a.n; ++j)
    for (long p = a.indptr[j]; p < a.indptr[j + 1]; ++p) {
      long i = a.indices[p];
      if (i < j && x[i] != 0 && x[j] != 0) {
        double w = a.data[p];
        if (x[i] == x[j]) { if (w > 0) c[0] += w; else c[1] -= w; }
        else if (w < 0) c[3] -= w;
        else c[2] += w;
      }
    }
}

double objective(const Csr& a, const std::vector<int>& x, double alpha, double beta) {
  double c[4];
  counts(a, x, c);
  double s1 = std::count(x.begin(), x.end(), 1), s2 = std::count(x.begin(), x.end(), 2);
  return (c[0] - c[1]) + alpha * (c[3] - c[2]) - beta * (s1 * s1 + s2 * s2);
}

double pol_e(const Csr& a, const std::vector<int>& x) {
  double c[4];
  counts(a, x, c);
  double total = c[0] + c[1] + c[2] + c[3];
  return total == 0 ? NAN : (c[0] + c[3] - c[1] - c[2]) / total;
}

std::vector<int> random_search(const Csr& a, Rng& rng) {
  std::uniform_int_distribution<int> label(0, 2);
  std::vector<int> x0(a.n);
  for (auto& v : x0) v = label(rng);
  return pcd_search(a, x0, nullptr, &rng, 1.0, 1.0 / a.n, 50);
}

double cl1_replicate(const Graph& g, unsigned long seed) {
  Rng rng(seed);
  Csr a = permuted_csr(g, rng);
  auto [value, u] = leading_eigen(a);
  double beta = 1.0 / a.n, best_f = -INFINITY;
  std::vector<int> best;
  auto consider = [&](std::vector<int> x) {
    double f = objective(a, x, 1.0, beta);
    if (f > best_f) { best_f = f; best = std::move(x); }
  };
  for (int r = 0; r < 5; ++r) consider(random_search(a, rng));
  std::vector<int> init(a.n);
  for (long i = 0; i < a.n; ++i) init[i] = u[i] >= 0 ? 1 : 2;
  consider(pcd_search(a, init, nullptr, &rng, 1.0, beta, 50));
  return pol_e(a, best);
}

double run_kernel(const std::string& kernel, const Graph& g, unsigned long seed) {
  Rng rng(seed);
  auto since = [](Clock::time_point t) { return std::chrono::duration<double>(Clock::now() - t).count(); };
  if (kernel == "permute_signs") { auto t = Clock::now(); permuted_csr(g, rng); return since(t); }
  if (kernel == "cl1_replicate") { auto t = Clock::now(); cl1_replicate(g, seed); return since(t); }
  Csr a = permuted_csr(g, rng);
  if (kernel == "leading_eigen") { auto t = Clock::now(); leading_eigen(a); return since(t); }
  if (kernel == "pcd_local_search") { auto t = Clock::now(); random_search(a, rng); return since(t); }
  throw std::runtime_error("unknown kernel " + kernel);
}

double rss_mb() {
  rusage usage{};
  getrusage(RUSAGE_SELF, &usage);
  return usage.ru_maxrss / 1024.0;
}

int main(int argc, char** argv) {
  auto t0 = Clock::now();
  std::string sub = argv[1];
  std::map<std::string, std::string> opt;
  for (int i = 2; i + 1 < argc; i += 2) opt[std::string(argv[i]).substr(2)] = argv[i + 1];
  auto num = [&](const char* k) { return std::stoul(opt.at(k)); };
  Graph g = read_tsv(opt.at("graph"));
  if (sub == "measure") {
    std::string kernel = opt.at("kernel");
    unsigned long reps = num("reps"), warmup = num("warmup"), seed = num("seed");
    int threads = num("threads");
    for (unsigned long w = 0; w < warmup; ++w) run_kernel(kernel, g, 1000000 + seed + w);
    std::cout << "startup," << std::chrono::duration<double>(Clock::now() - t0).count() << "\n";
    if (threads == 1) {
      for (unsigned long r = 1; r <= reps; ++r)
        std::cout << kernel << ",1," << r << "," << run_kernel(kernel, g, seed + r) << "," << rss_mb() << "\n";
    } else {
      auto t = Clock::now();
#pragma omp parallel for num_threads(threads) schedule(dynamic)
      for (long r = 1; r <= long(reps); ++r) run_kernel(kernel, g, seed + r);
      double wall = std::chrono::duration<double>(Clock::now() - t).count();
      std::cout << kernel << "," << threads << ",-1," << wall / reps << "," << rss_mb() << "\n";
    }
  } else if (sub == "eig") {
    auto [value, vec] = leading_eigen(build_csr(g.n, g.u, g.v, g.sign));
    std::cout << nlohmann::json{{"value", value}, {"vector", vec}}.dump() << "\n";
  } else if (sub == "pcd-replay") {
    std::ifstream in(opt.at("fixture"));
    auto fx = nlohmann::json::parse(in);
    auto x0 = fx["pcd"]["x0"].get<std::vector<int>>();
    auto orders = fx["pcd"]["orders"].get<std::vector<std::vector<long>>>();
    Csr a = build_csr(g.n, g.u, g.v, g.sign);
    auto x = pcd_search(a, x0, &orders, nullptr, 1.0, 1.0 / a.n, 50);
    std::cout << nlohmann::json{{"x", x}, {"objective", objective(a, x, 1.0, 1.0 / a.n)}}.dump() << "\n";
  } else if (sub == "cl1-stats") {
    unsigned long reps = num("reps"), seed = num("seed");
    int threads = num("threads");
    std::vector<double> vals(reps);
#pragma omp parallel for num_threads(threads) schedule(dynamic)
    for (long r = 1; r <= long(reps); ++r) vals[r - 1] = cl1_replicate(g, seed + r);
    double mean = 0, ss = 0;
    for (double v : vals) mean += v;
    mean /= reps;
    for (double v : vals) ss += (v - mean) * (v - mean);
    std::cout << nlohmann::json{{"mean", mean}, {"sd", std::sqrt(ss / (reps - 1))}, {"reps", reps}}.dump() << "\n";
  } else {
    throw std::runtime_error("unknown subcommand " + sub);
  }
  return 0;
}
```

- [ ] **Step 3: Compilar**

Run: `cmake -S cpp -B cpp/build && cmake --build cpp/build -j`. Expected: `[100%] Built target skb`.

- [ ] **Step 4: Paridad**

Run: `.venv/bin/pytest tests/test_parity.py -k cpp`. Expected: `18 passed`.

- [ ] **Step 5: Commit**

```bash
git add cpp/CMakeLists.txt cpp/src
git commit -m "feat: C++ implementation [IDS-XXX]"
```

---

### Task 10: Orquestador y configuraciones

**Files:**
- Create: `python/skb/runner.py`, `bench.py`, `configs/quick.yaml`, `configs/full.yaml`, `configs/ci.yaml`
- Test: `tests/test_runner.py` (agregar)

- [ ] **Step 1: Test que falla.** Agregar `import csv` y `from skb import runner` a los imports del inicio de `tests/test_runner.py`, y esta función al final:

```python
def test_run_writes_rows_and_skips_timed_out_impls(tmp_path, monkeypatch):
    calls = []

    def fake_measure(impl, graph, kernel, reps, warmup, threads, seed, timeout):
        calls.append((impl, graph.name, kernel, threads))
        if impl == "slow" and "1000-" in graph.name:
            raise runner.Timeout()
        rows = [{"kernel": kernel, "threads": threads, "rep": r, "seconds": 0.1, "peak_rss_mb": 5.0}
                for r in range(1, reps + 1)]
        return 0.5, rows, 1.0

    monkeypatch.setattr(runner, "measure", fake_measure)
    monkeypatch.setattr(runner, "parity_ok", lambda impl: True)
    config = {"mode": "t", "sizes": [500, 1000, 2000], "seeds": [1],
              "networks": [{"name": "planted", "synthetic": True}],
              "impls": ["fast", "slow"], "kernels": ["cl1_replicate"], "threads": [1],
              "reps": 2, "warmup": 1, "timeout": 5}
    out = runner.run(config, tmp_path / "out", tmp_path / "data", paper_data=None)
    rows = list(csv.DictReader(open(out)))
    slow = [r for r in rows if r["impl"] == "slow"]
    assert [r["status"] for r in slow if r["edges"] == "1000"] == ["timeout"]
    assert not [r for r in slow if r["edges"] == "2000"]
    assert len([r for r in rows if r["impl"] == "fast" and r["status"] == "ok"]) == 6
    assert ("slow", "planted-2000-s1.tsv", "cl1_replicate", 1) not in calls
```

Run: `.venv/bin/pytest tests/test_runner.py`. Expected: FAIL, `cannot import name 'runner'`.

- [ ] **Step 2: Implementación**

`python/skb/runner.py`:

```python
"""Measurement loop: sizes in increasing order, every implementation at one
size before the next, one CSV row per measurement written as soon as it
exists."""

from __future__ import annotations

import csv
import subprocess
import sys
import time
from pathlib import Path

from skb.graph import read_tsv
from skb.impls import ROOT, command, parse_measure
from skb.samples import ensure_sample

COLUMNS = ["impl", "network", "edges", "nodes", "seed", "kernel", "threads", "rep", "seconds",
           "peak_rss_mb", "startup_seconds", "process_seconds", "status", "commit"]


class Timeout(Exception):
    pass


def git_commit() -> str:
    result = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
                            capture_output=True, text=True)
    return result.stdout.strip() or "unknown"


def measure(impl, graph, kernel, reps, warmup, threads, seed, timeout):
    args = ["measure", "--graph", str(graph), "--kernel", kernel, "--reps", str(reps),
            "--warmup", str(warmup), "--threads", str(threads), "--seed", str(seed)]
    start = time.perf_counter()
    try:
        result = subprocess.run(command(impl, args, threads), cwd=ROOT, capture_output=True,
                                text=True, timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        raise Timeout() from exc
    if result.returncode != 0:
        raise RuntimeError(f"{impl} failed on {graph}:\n{result.stderr}")
    startup, rows = parse_measure(result.stdout)
    return startup, rows, time.perf_counter() - start


def parity_ok(impl: str) -> bool:
    result = subprocess.run([sys.executable, "-m", "pytest", "tests/test_parity.py", "-k", impl, "-q"],
                            cwd=ROOT, capture_output=True, text=True)
    print(result.stdout.strip().splitlines()[-1] if result.stdout else result.stderr, flush=True)
    return result.returncode == 0


def run(config: dict, out_dir: Path, data_dir: Path, paper_data: Path | None) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / "runs.csv"
    commit = git_commit()
    impls = [i for i in config["impls"] if parity_ok(i)]
    dead: set[str] = set()
    new = not out.exists()
    with open(out, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        if new:
            writer.writeheader()
        for edges in config["sizes"]:
            for spec in config["networks"]:
                for seed in config["seeds"]:
                    graph = ensure_sample(spec, edges, seed, data_dir, paper_data)
                    nodes = read_tsv(graph).n
                    base = {"network": spec["name"], "edges": edges, "nodes": nodes, "seed": seed,
                            "commit": commit}
                    for impl in impls:
                        if impl in dead:
                            continue
                        for threads in config["threads"]:
                            for kernel in config["kernels"]:
                                print(f"[{impl}] {spec['name']} {edges} s{seed} {kernel} t{threads}",
                                      flush=True)
                                try:
                                    startup, rows, wall = measure(
                                        impl, graph, kernel, config["reps"], config["warmup"],
                                        threads, seed, config["timeout"])
                                except Timeout:
                                    writer.writerow({**base, "impl": impl, "kernel": kernel,
                                                     "threads": threads, "status": "timeout"})
                                    f.flush()
                                    dead.add(impl)
                                    break
                                for row in rows:
                                    writer.writerow({**base, **row, "impl": impl, "status": "ok",
                                                     "startup_seconds": startup,
                                                     "process_seconds": wall})
                                f.flush()
                            if impl in dead:
                                break
    return out
```

`bench.py`:

```python
"""python bench.py --mode quick|full|ci: measures every implementation that
passes parity and appends rows to results/<mode>/runs.csv."""

import argparse
import os
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent / "python"))

from skb.impls import available  # noqa: E402
from skb.runner import run  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", required=True, choices=["quick", "full", "ci"])
    parser.add_argument("--impls", nargs="*", help="subset of implementations")
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    config = yaml.safe_load((root / "configs" / f"{args.mode}.yaml").read_text())
    config["impls"] = [i for i in (args.impls or config["impls"]) if i in available()]
    paper = os.environ.get("SIGNED_DATA")
    out = run(config, root / "results" / args.mode, root / "data", Path(paper) if paper else None)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
```

`configs/quick.yaml`:

```yaml
mode: quick
sizes: [10000, 30000, 100000]
seeds: [1]
networks:
  - {name: wikiconflict, arrow: social/wikiconflict.edges.arrow}
  - {name: epinions, arrow: social/epinions.edges.arrow}
  - {name: slashdot, arrow: social/slashdot-zoo.edges.arrow}
  - {name: planted, synthetic: true}
impls: [julia, rust, cpp, numba]
kernels: [permute_signs, leading_eigen, pcd_local_search, cl1_replicate]
threads: [1]
reps: 5
warmup: 1
timeout: 120
```

`configs/full.yaml`:

```yaml
mode: full
sizes: [10000, 30000, 100000, 300000, 1000000]
seeds: [1, 2, 3]
networks:
  - {name: wikiconflict, arrow: social/wikiconflict.edges.arrow}
  - {name: epinions, arrow: social/epinions.edges.arrow}
  - {name: slashdot, arrow: social/slashdot-zoo.edges.arrow}
  - {name: planted, synthetic: true}
impls: [julia, rust, cpp, numba]
kernels: [permute_signs, leading_eigen, pcd_local_search, cl1_replicate]
threads: [1, 12]
reps: 30
warmup: 3
timeout: 600
```

`configs/ci.yaml`:

```yaml
mode: ci
sizes: [10000]
seeds: [1]
networks:
  - {name: planted, synthetic: true}
impls: [julia, rust, cpp, numba]
kernels: [cl1_replicate]
threads: [1]
reps: 3
warmup: 1
timeout: 300
```

- [ ] **Step 3: Tests pasan**

Run: `.venv/bin/pytest tests/test_runner.py`. Expected: `5 passed`.

- [ ] **Step 4: Commit**

```bash
git add python/skb/runner.py bench.py configs tests/test_runner.py
git commit -m "feat: benchmark runner with quick, full and ci modes [IDS-XXX]"
```

---

### Task 11: Reporte y regla de decisión

**Files:**
- Create: `python/skb/report.py`, `report.py`
- Test: `tests/test_report.py`

- [ ] **Step 1: Test que falla**

`tests/test_report.py`:

```python
import pandas as pd

from skb.report import decide, summary


def frame(times):
    rows = []
    for impl, t in times.items():
        for rep in range(3):
            rows.append({"impl": impl, "network": "x", "edges": 1000, "nodes": 100, "seed": 1,
                         "kernel": "cl1_replicate", "threads": 12, "rep": -1, "seconds": t,
                         "status": "ok"})
    return pd.DataFrame(rows)


def test_summary_medians():
    s = summary(frame({"julia": 1.0, "rust": 2.0}))
    assert s.loc[s.impl == "rust", "median"].item() == 2.0


def test_rust_wins_within_one_and_a_half():
    assert decide(frame({"julia": 1.0, "rust": 1.4, "cpp": 1.0, "numba": 5.0}))["winner"] == "rust"


def test_julia_stays_when_rust_is_slower():
    assert decide(frame({"julia": 1.0, "rust": 1.6, "cpp": 0.9, "numba": 5.0}))["winner"] == "julia"


def test_cpp_only_with_a_clear_margin():
    assert decide(frame({"julia": 1.0, "rust": 1.6, "cpp": 0.6, "numba": 5.0}))["winner"] == "cpp"


def test_numba_flagged_when_close():
    assert decide(frame({"julia": 1.0, "rust": 1.0, "cpp": 1.0, "numba": 1.8}))["numba_candidate"]
```

Run: `.venv/bin/pytest tests/test_report.py`. Expected: FAIL. Antes, agregar `pandas>=2.2` a `dependencies` en `pyproject.toml` y correr `.venv/bin/pip install -e ".[dev]"`.

- [ ] **Step 2: Implementación**

`python/skb/report.py`:

```python
"""Table, scaling plot and decision rule (spec, 'Regla de decision') from
runs.csv, usable while a run is still writing it."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

COMPILED = ("julia", "rust", "cpp")


def summary(df: pd.DataFrame) -> pd.DataFrame:
    ok = df[df.status == "ok"]
    g = ok.groupby(["kernel", "threads", "edges", "impl"]).seconds
    out = g.agg(median="median", q25=lambda s: s.quantile(0.25), q75=lambda s: s.quantile(0.75),
                n="size").reset_index()
    return out


def decide(df: pd.DataFrame) -> dict:
    ok = df[(df.status == "ok") & (df.kernel == "cl1_replicate")]
    if ok.empty:
        return {"winner": None, "reason": "sin mediciones de cl1_replicate"}
    threads = ok.threads.max()
    top = ok[ok.threads == threads]
    edges = top[top.impl == "julia"].edges.max() if "julia" in set(top.impl) else top.edges.max()
    med = top[top.edges == edges].groupby("impl").seconds.median()
    if "julia" not in med:
        return {"winner": None, "reason": "sin dato de Julia en el mayor tamaño"}
    julia = med["julia"]
    others = {k: v for k, v in med.items() if k != "cpp"}
    if "cpp" in med and med["cpp"] * 1.5 < min(others.values()):
        winner, reason = "cpp", "C++ gana al resto por más de 1,5x"
    elif "rust" in med and med["rust"] <= 1.5 * julia:
        winner, reason = "rust", f"Rust a {med['rust'] / julia:.2f}x de Julia"
    else:
        winner, reason = "julia", "Rust más lento que 1,5x de Julia o sin paridad"
    fastest = min(v for k, v in med.items() if k in COMPILED)
    numba = bool("numba" in med and med["numba"] < 2 * fastest)
    return {"winner": winner, "reason": reason, "edges": int(edges), "threads": int(threads),
            "numba_candidate": numba, "medians": med.to_dict()}


def write(results: Path) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    df = pd.read_csv(results / "runs.csv")
    s = summary(df)
    lines = [f"# Reporte: {results.name}", ""]
    for (kernel, threads), part in s.groupby(["kernel", "threads"]):
        table = part.pivot(index="edges", columns="impl", values="median")
        lines += [f"## {kernel}, {threads} hilo(s): mediana en segundos", "",
                  table.to_markdown(floatfmt=".4g"), ""]
    timeouts = df[df.status == "timeout"]
    if not timeouts.empty:
        lines += ["## Timeouts", "", timeouts[["impl", "network", "edges", "kernel", "threads"]]
                  .to_markdown(index=False), ""]
    d = decide(df)
    lines += ["## Regla de decisión", "", f"- Ganador: **{d['winner']}** ({d['reason']})"]
    if d.get("medians"):
        lines += [f"- Medido en {d['edges']} aristas con {d['threads']} hilo(s)",
                  f"- Numba candidato por simplicidad: {'sí' if d['numba_candidate'] else 'no'}"]
    lines += ["", "Julia usa su `permute_signs` actual (reconstrucción con `sparse`, que ordena); "
              "el resto reconstruye el CSR por conteo."]
    report = results / "report.md"
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    kernels = sorted(s.kernel.unique())
    fig, axes = plt.subplots(1, len(kernels), figsize=(4.5 * len(kernels), 4), squeeze=False)
    for ax, kernel in zip(axes[0], kernels):
        part = s[(s.kernel == kernel) & (s.threads == s.threads.min())]
        for impl, line in part.groupby("impl"):
            ax.loglog(line.edges, line["median"], marker="o", label=impl)
        ax.set_title(kernel)
        ax.set_xlabel("aristas")
        ax.set_ylabel("segundos por réplica")
    axes[0][0].legend()
    fig.tight_layout()
    fig.savefig(results / "scaling.png", dpi=120)
    return report
```

`report.py`:

```python
"""python report.py results/<mode>: report.md and scaling.png from runs.csv."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "python"))

from skb.report import write  # noqa: E402

if __name__ == "__main__":
    print(f"wrote {write(Path(sys.argv[1]))}")
```

Agregar `tabulate>=0.9` a `dependencies` (lo usa `to_markdown`) y reinstalar con `.venv/bin/pip install -e ".[dev]"`.

- [ ] **Step 3: Tests pasan**

Run: `.venv/bin/pytest tests/test_report.py`. Expected: `5 passed`.

- [ ] **Step 4: Commit**

```bash
git add pyproject.toml python/skb/report.py report.py tests/test_report.py
git commit -m "feat: report with scaling plot and decision rule [IDS-XXX]"
```

---

### Task 12: Primera corrida en modo quick

**Files:** ninguno (los resultados quedan en `results/quick/`, fuera de git).

- [ ] **Step 1: Correr**

```bash
export SIGNED_DATA=$HOME/projects/signed-networks-cleavages/data/processed
.venv/bin/python bench.py --mode quick
```

Expected:
- primero, una línea de paridad por implementación, cada una con `18 passed`;
- después, una línea `[impl] red tamaño ...` por medición;
- al final, `wrote .../results/quick/runs.csv`.

- [ ] **Step 2: Reporte (se puede correr a mitad de corrida)**

Run: `.venv/bin/python report.py results/quick`. Expected: `wrote results/quick/report.md`, más `scaling.png`.

- [ ] **Step 3: Revisar** `results/quick/report.md` y `scaling.png`. Mostrárselos a Benjamín antes de lanzar el modo `full`.

---

### Task 13: CI

**Files:**
- Create: `.github/workflows/ci.yml`

- [ ] **Step 1: Workflow**

`.github/workflows/ci.yml`:

```yaml
name: ci

on:
  push:
    branches: [main]
  pull_request:

env:
  PAPER_REF: main

jobs:
  bench:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/checkout@v4
        with:
          repository: bpalas/signed-networks-cleavages
          ref: ${{ env.PAPER_REF }}
          path: paper
      - uses: actions/setup-python@v5
        with:
          python-version: "3.12"
      - uses: julia-actions/setup-julia@v2
        with:
          version: "1"
      - uses: dtolnay/rust-toolchain@stable
      - run: sudo apt-get update && sudo apt-get install -y cmake libeigen3-dev
      - run: pip install -e ".[dev]"
      - run: ruff check python tests bench.py report.py
      - run: SIGNED_PAPER=$GITHUB_WORKSPACE/paper julia julia/setup.jl
      - run: cargo build --release --manifest-path rust/Cargo.toml
      - run: cmake -S cpp -B cpp/build && cmake --build cpp/build -j
      - run: python -m pytest
      - run: python bench.py --mode ci
      - run: python report.py results/ci
      - uses: actions/upload-artifact@v4
        with:
          name: bench-ci
          path: results/ci
```

En la CI no se usa `-C target-cpu=native`: el runner no es la máquina de medición.

- [ ] **Step 2: Commit y push (con autorización de Benjamín)**

```bash
git add .github/workflows/ci.yml
git commit -m "ci: build, parity and smoke benchmark [IDS-XXX]"
git push
```

Requisito: el repo del paper en GitHub tiene que tener el commit de `SignedRoles` que la CI espera. Hoy `main` local está adelantado respecto de `origin/main`, así que primero hay que hacer push del repo del paper, con autorización.

- [ ] **Step 3: Revisar la corrida**

Run: `gh run list -R bpalas/signed-kernels-bench -L 1`. Expected: `completed success`.

---

### Task 14: Documentación

**Files:**
- Modify: `README.md`, `docs/superpowers/specs/2026-12-17-kernel-benchmark-design.md`

- [ ] **Step 1: README.** Reemplazar "Estado: diseño..." por las secciones "Requisitos" (Task 0), "Uso" (los comandos de las Tasks 10 a 12) y "Cómo agregar una implementación" (la interfaz común).

- [ ] **Step 2: Spec.** Agregar una sección "Ajustes de implementación" con las 5 decisiones del inicio de este plan.

- [ ] **Step 3: Commit**

```bash
git add README.md docs/superpowers/specs
git commit -m "docs: usage and implementation adjustments [IDS-XXX]"
```
