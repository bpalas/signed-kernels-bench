# signed-kernels-bench

Benchmark del núcleo de cómputo para detectar clivajes en redes con signo
(la definición DF4 de [signed-networks-cleavages](https://github.com/bpalas/signed-networks-cleavages)).
Compara la misma réplica del nulo de Cl1 (permutación de signos, vector
propio líder y búsqueda local de PCD) en Julia, Rust, C++ y Python con Numba,
sobre submuestras de redes reales de 10k a 1M aristas.

Su objetivo es decidir el lenguaje del núcleo antes de escalar y distribuir
la herramienta. El diseño y la regla de decisión están en
[docs/superpowers/specs/2026-12-17-kernel-benchmark-design.md](docs/superpowers/specs/2026-12-17-kernel-benchmark-design.md).

Estado: diseño. Las implementaciones vienen después.
