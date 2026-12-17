# signed-kernels-bench

Benchmark del núcleo de cómputo para detectar clivajes en redes con signo
(la definición DF4 de [signed-networks-cleavages](https://github.com/bpalas/signed-networks-cleavages)).
Compara la misma réplica del nulo de Cl1 (permutación de signos, vector
propio líder y búsqueda local de PCD) en Julia, Rust, C++ y Python con Numba,
sobre submuestras de redes reales de 10k a 1M aristas.

Su objetivo es decidir el lenguaje del núcleo antes de escalar y distribuir
la herramienta. El diseño y la regla de decisión están en
[docs/superpowers/specs/2026-12-17-kernel-benchmark-design.md](docs/superpowers/specs/2026-12-17-kernel-benchmark-design.md).

## Requisitos

- WSL/Ubuntu con `sudo apt install cmake libeigen3-dev rustc cargo` (Rust se
  instala desde apt en este entorno).
- Julia ≥ 1.10.
- Python ≥ 3.11 con un entorno virtual:

  ```
  python -m venv .venv && source .venv/bin/activate
  pip install -e ".[dev]"
  ```

- El repo del paper (`signed-networks-cleavages`) al lado de este, o su ruta
  en `SIGNED_PAPER`. Luego el entorno de Julia:

  ```
  julia julia/setup.jl
  ```

- Compilar Rust y C++:

  ```
  (cd rust && RUSTFLAGS="-C target-cpu=native" cargo build --release)
  cmake -S cpp -B cpp/build && cmake --build cpp/build -j
  ```

## Uso

```
export SIGNED_DATA=.../signed-networks-cleavages/data/processed
python bench.py --mode quick          # o full, o ci
python bench.py --mode quick --impls rust cpp
python report.py results/quick
```

Los resultados se agregan a `results/<modo>/runs.csv`, una fila por medición
con su estado (`ok`, `timeout`, `too_small` o `error`). Una corrida
interrumpida se retoma con el mismo comando: se saltan las mediciones que ya
están `ok` o `too_small` con el mismo commit.

El reporte se puede generar mientras la corrida sigue en marcha. Por defecto
usa solo las filas del último commit; `python report.py results/quick
--all-commits` las mezcla todas. La regla de decisión solo se aplica con
datos del modo `full` (`cl1_replicate` con 12 hilos en 300k y 1M aristas);
con otros datos el reporte muestra razones provisionales contra Julia, sin
ganador.

## Interfaz común

Todas las implementaciones aceptan estos subcomandos (`<impl>` es el comando
de cada una, ver `python/skb/impls.py`):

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

Para agregar una implementación, se suma a `IMPLS` en `python/skb/impls.py`
y debe pasar `pytest tests/test_parity.py -k <impl>`.

## Equidad de la medición

- Cada implementación corre en un solo hilo con `--threads 1`: los hilos de
  BLAS y OpenMP se fijan en 1 en Numba, C++ compila con
  `EIGEN_DONT_PARALLELIZE`, y Julia usa `BLAS.set_num_threads(1)` y desactiva
  los hilos de KrylovKit.
- Se calcula un solo par propio en todas. Julia usa un `leading1` local sobre
  KrylovKit, no el `leading_eigen` de SignedRoles, que calcula dos pares.
- Los reinicios de PCD se siembran desde cada réplica.
- Con varios hilos, las entradas se construyen antes de iniciar el reloj.
- La tolerancia 1e-10 es relativa a |θ| en ARPACK, Spectra y Rust, pero
  absoluta en KrylovKit.
- El `permute_signs` de Julia reconstruye la matriz con `sparse()`, que
  ordena; las otras implementaciones reconstruyen por conteo.
- El modo con hilos de Numba es un pool de procesos, y su RSS es la suma de
  los procesos.
