# Benchmark de kernels para redes con signo: diseño

Fecha: 2026-12-17. Estado: aprobado en conversación, pendiente de revisión escrita.

## Para qué

El repo del paper (`signed-networks-cleavages`) calcula las cuatro cláusulas
de clivaje (DF4) con un núcleo en Julia. Antes de fijar el stack definitivo
queremos medir si conviene otro lenguaje para ese núcleo, pensando en dos
cosas:

1. Escalar a redes de hasta ~1M de aristas.
2. Poder distribuir después la herramienta para usuarios de Python (`pip`).

Este repo mide el mismo núcleo en cuatro implementaciones y entrega una
recomendación con números. No reemplaza al pipeline del paper ni toca su
código: es una herramienta de decisión.

## Candidatos

| Implementación | Vector propio líder | Cómo se llama desde Python |
|---|---|---|
| Julia (`SignedRoles` del repo del paper) | KrylovKit (`eigsolve`, Krylov-Schur) | proceso aparte |
| Rust | Lanczos con reinicio propio (el ecosistema no trae un solver disperso maduro) | PyO3 + maturin, y binario propio |
| C++ | Spectra (Lanczos con reinicio implícito, header-only) sobre Eigen | pybind11, y binario propio |
| Python + Numba | `scipy.sparse.linalg.eigsh` (ARPACK) | nativo |

Cada implementación usa el solver maduro de su ecosistema cuando existe. Que
Rust necesite uno propio es parte de lo que se mide: costo de desarrollo y
riesgo.

## Kernels

Los cuatro kernels están definidos por la implementación de referencia en
Julia (`julia/SignedRoles/src/pcd.jl`, `df4.jl` y `axis.jl` del repo del
paper, commit `acc42ab`).

1. **`permute_signs`**: se toman las aristas del triángulo superior, se
   permutan sus signos (Fisher-Yates) y se reconstruye la matriz simétrica
   con la misma topología.
2. **`leading_eigen`**: el mayor valor propio algebraico (no el de mayor
   módulo) y su vector, sobre la matriz de signos dispersa y simétrica.
   Vector inicial 1/√n, tolerancia de residuo 1e-10, signo global fijado
   para que la entrada de mayor módulo sea positiva.
3. **`pcd_local_search`**: la búsqueda local de mejor respuesta de PCD con
   k = 2, α = 1, β = 1/n y como máximo 50 barridos. Objetivo
   f = (N⁺intra − N⁻intra) + α(N⁻inter − N⁺inter) − β Σ|S_m|². La ganancia
   de mover el nodo i al bloque c es (1+α)M[i,c] − α·η_i − β(2s_c + 1), y
   la del bloque neutro es 0. Solo se mueve si mejora en más de 1e-12.
4. **`cl1_replicate`**: una réplica completa del nulo de Cl1. Permuta los
   signos, calcula el vector propio líder, corre PCD con 5 reinicios
   aleatorios más uno desde los lados del vector propio, y calcula POL_e
   sobre la mejor partición. Es la unidad de trabajo que domina el costo de
   DF4.

La búsqueda local es secuencial en todas las implementaciones. El
paralelismo es solo entre réplicas, como en el pipeline.

## Paridad (antes de medir)

Las implementaciones usan generadores aleatorios distintos, así que la
paridad se prueba con entradas fijas que exporta Julia:

- **Vector propio:** en 6 redes de prueba (entre 50 y 5.000 nodos, incluidas
  dos permutadas), el valor propio tiene que coincidir con el de Julia hasta
  1e-8 relativo y el vector hasta 1e-6 en norma.
- **PCD:** Julia exporta la partición inicial y el orden de visita de cada
  barrido. Cada implementación replica la búsqueda con esas entradas y tiene
  que dar exactamente la misma partición y el mismo objetivo (hasta 1e-9).
- **Réplica de Cl1:** en 200 réplicas por red de prueba, la media y la
  desviación de POL_e tienen que caer dentro del error de Monte Carlo de las
  de Julia (|Δmedia| < 3 errores estándar).

La implementación que no pasa la paridad no entra a las mediciones. Los
fixtures viven en `fixtures/` y se generan con `julia/export_fixtures.jl`.

## Datos y submuestras

- **Redes reales** desde `data/processed` del repo del paper (ruta en la
  variable `SIGNED_DATA`): wikiconflict (2M aristas), Epinions y Slashdot.
- **Submuestras por bola BFS:** desde un nodo semilla se agregan vecinos por
  capas hasta alcanzar el tamaño pedido, y la última capa se recorta. Así se
  conserva la estructura local, cosa que no pasa al muestrear aristas al
  azar.
- **Control sintético:** redes plantadas de dos bandos (el generador de
  `build_synthetic.py`) de los mismos tamaños.
- Tamaños: 10k, 30k, 100k, 300k y 1M de aristas.
- Las redes reales se agregan sobre todos los periodos como
  `pooled_adjacency` del paper: cada par toma el signo de la suma de
  `sign * weight` (solo `sign` si no hay columna `weight`), y los pares que
  se cancelan se descartan.
- Las submuestras se guardan en
  `data/samples/<red>-<tamaño>-s<semilla>-v<versión>.tsv`, fuera de git, y se
  reutilizan entre corridas. La versión sube cuando cambia cómo se
  construyen, así no se reusan muestras viejas.

## Modos

| | `quick` | `full` |
|---|---|---|
| Tamaños | 10k, 30k, 100k | 10k, 30k, 100k, 300k, 1M |
| Semillas por tamaño y red | 1 | 3 |
| Réplicas por medición | 5 (+1 de calentamiento) | 30 (+3) |
| Hilos | 1 | 1 y 12 |
| Límite por medición | 2 min | 10 min |
| Duración esperada | 5 a 15 min | horas |

Se corre con `python bench.py --mode quick` o `--mode full`.

## Orden y resultados parciales

- Se recorre por tamaño: todos los lenguajes en 10k, después todos en 30k, y
  así hasta el mayor. A los pocos minutos ya hay una comparación completa en
  tamaño chico.
- Cada medición se agrega como fila a `results/<modo>/runs.csv` apenas
  termina. Columnas: `impl, network, edges, nodes, seed, kernel, threads,
  rep, seconds, peak_rss_mb, startup_seconds, process_seconds, status,
  commit`.
- `python report.py results/<modo>` arma el reporte con lo que haya hasta ese
  momento (ver "Reporte"). Se puede mirar a mitad de corrida.
- Si una implementación pasa el límite en una medición, se salta el resto de
  esa implementación en esa red y ese tamaño, pero sigue en las otras redes
  del mismo tamaño. Antes de pasar al tamaño siguiente queda fuera de los
  mayores, y la medición queda como `timeout` en el reporte.
- Las corridas se pueden retomar: antes de medir se lee el `runs.csv`
  existente (si sus columnas no son las esperadas, la corrida se detiene con
  un error) y se saltan las mediciones que ya tienen estado `ok` o
  `too_small` con el mismo commit.
- Cada medición corre en su propio grupo de procesos; al pasar el límite se
  mata el grupo completo, incluidos los procesos hijos.
- El arranque y la compilación (el JIT de Julia y de Numba) se miden aparte y
  no cuentan en el tiempo por réplica.

## Regla de decisión (fijada antes de medir)

Sobre `cl1_replicate` en el modo `full`, a 300k y 1M de aristas, con 12
hilos:

- **Rust** si queda a no más de 1,5× del tiempo de Julia y pasa la paridad.
  Se prefiere por la distribución con `pip`.
- **Julia** se queda si Rust es más lento que eso o si su vector propio no
  es confiable (no converge o falla la paridad).
- **Python + Numba** es candidato si queda a menos de 2× del compilado más
  rápido, por simplicidad de stack.
- **C++** solo si gana al resto por más de 1,5×, por su costo de build y
  distribución.

Cómo se calcula:

- La regla se aplica solo si hay filas `ok` de `cl1_replicate` con 12 hilos
  en 300k y en 1M aristas. Si faltan, el reporte dice "regla no aplicable"
  y muestra las razones por tamaño como provisionales (con el mayor número
  de hilos medido), sin ganador.
- Para cada tamaño se toma la mediana de segundos por (red, semilla) e
  implementación. Solo cuentan los puntos (red, semilla) en que todas las
  implementaciones medidas en ese tamaño tienen mediana `ok`. En cada punto
  se divide la mediana de cada implementación por la de Julia, y por tamaño
  se resume con la media geométrica de esas razones.
- Rust gana si su razón es ≤ 1,5 en los dos tamaños (estar en los datos
  implica que pasó la paridad). C++ gana solo si es más de 1,5× más rápido
  que cada una de las otras en los dos tamaños. Numba es candidato si su
  razón es menor que 2× la del compilado más rápido en los dos tamaños. Si
  nada de eso se cumple, se queda Julia.

El reporte final aplica la regla y la justifica con la tabla.

## Reporte

- Por kernel y número de hilos, una tabla por red con la mediana y el rango
  intercuartil (`0.034 [0.031–0.036]`) por tamaño e implementación. Las
  redes no se mezclan en una sola mediana.
- Secciones de `Timeouts` y `Errores` con las mediciones en esos estados.
- Curva de escala: tiempo contra aristas, log-log, una línea por
  implementación y red (color por implementación, marcador por red).
- Por defecto solo usa las filas del último commit presente en `runs.csv`;
  `--all-commits` las mezcla todas.
- Notas: `peak_rss_mb` es el VmHWM del proceso que mide (en Numba con varios
  hilos, la suma de los procesos del pool); `startup_seconds` se mide desde
  un punto distinto en cada lenguaje, y `process_seconds` cubre el proceso
  completo.

## Estructura del repo

```
signed-kernels-bench/
  bench.py               orquestador: submuestras, lanzamiento, paridad
  report.py              tabla y curva de escala desde runs.csv
  configs/quick.yaml, configs/full.yaml
  python/samples.py      bolas BFS y control sintético
  julia/                 Project.toml con SignedRoles fijado a un commit,
                         bench.jl, export_fixtures.jl
  rust/                  crate (lib + bin), PyO3 con maturin
  cpp/                   CMake, Eigen y Spectra, pybind11 y binario
  numba/                 kernels.py
  fixtures/              entradas y salidas de referencia de Julia
  tests/                 paridad por implementación (pytest)
  results/               fuera de git
  data/samples/          fuera de git
```

Cada implementación expone el mismo binario de línea de comandos:
`<impl> --kernel <k> --network <arrow> --reps <r> --threads <t> --out <csv>`.
Escribe filas del esquema común y no hay ningún intermediario entre ella y
el orquestador.

Dependencia de Julia: `SignedRoles` se agrega desde el repo del paper en
GitHub, fijado a un commit. Mientras el commit no esté en GitHub, se usa la
ruta local del repo del paper.

## CI

En GitHub Actions, en cada push y pull request:

1. Se compila cada implementación (Rust con cargo, C++ con CMake, Julia con
   `Pkg.instantiate`, Numba con pip).
2. Se corren los tests de paridad contra `fixtures/`.
3. Se corre una prueba de humo: `python bench.py --mode ci`, que mide
   `cl1_replicate` con 1 hilo en la muestra plantada de 10k (la CI no tiene
   las redes reales). El CSV y el reporte se suben como artifact.

En esta etapa la CI no construye el wheel de Rust: queda para cuando se
agreguen los bindings de Python.

El modo `full` no corre en la CI: los runners compartidos son lentos y
ruidosos para medir tiempos. Se corre a mano en una máquina fija y su
`runs.csv` se publica en `results/` con el commit y el hardware anotados.

## Ajustes de implementación

Decisiones que precisan este spec, tomadas al escribir el plan y construir
las implementaciones:

1. **Formato común de grafo: texto, no Arrow.** Las cuatro implementaciones
   leen el mismo `.tsv`. Primera línea `n m`; luego `m` líneas `u v s`, con
   `u < v`, nodos `0..n-1` y `s` en {1, -1}. La lectura cuenta como arranque,
   no como réplica.
2. **Sin bindings de Python en esta etapa.** Se mide con binarios; PyO3 y
   pybind11 no influyen en los tiempos.
3. **`permute_signs` en Rust, C++ y Numba:** se barajan los signos de la
   lista de aristas `u < v` (Fisher-Yates) y se reconstruye el CSR simétrico
   por conteo, en O(n+m). Julia usa su `permute_signs` actual (`sparse()`,
   que ordena); el reporte lo anota.
4. **Semillas:** la réplica `r` usa la semilla `seed + r` en el generador de
   cada lenguaje (`Xoshiro` en Julia, `Xoshiro256PlusPlus` en Rust,
   `mt19937_64` en C++, el generador global de NumPy dentro de Numba). Los
   valores no coinciden entre lenguajes; la paridad se prueba con entradas
   fijas.
5. **Con más de un hilo** cada medición es una sola fila con `rep = -1` y
   `seconds` igual al tiempo total dividido por las réplicas.

Además:

- **Solver propio por lenguaje.** Rust implementa Lanczos con reinicio
  grueso (se conservan 20 vectores de Ritz, con reortogonalización DGKS).
  Julia calcula un solo par con KrylovKit. C++ usa Spectra y Numba usa
  ARPACK.
- **Estados de una medición.** Además de `ok` y `timeout`, `runs.csv` registra
  `too_small` (la red no tiene componente conexa del tamaño pedido) y `error`
  (la implementación falló).
- **El tamaño de 1M aristas del modo `full` puede ser inalcanzable** para
  Epinions y Slashdot, porque su mayor componente conexa tiene menos
  aristas. Esas filas quedan como `too_small`.

## Fuera de alcance

- Portar DF4 completo, o cualquier cláusula fuera de Cl1, a otro lenguaje.
- El scaffold y el CI/CD definitivos del repo del paper: se deciden con el
  resultado de este benchmark.
- GPU y clúster.
- Empaquetar y publicar en PyPI, y construir el wheel de Rust: se
  posterga junto con los bindings.
