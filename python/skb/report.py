from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

COMPILED = ("julia", "rust", "cpp")
DECISION_KERNEL = "cl1_replicate"
DECISION_SIZES = (300_000, 1_000_000)
DECISION_THREADS = 12
NOT_APPLICABLE = ("regla no aplicable: faltan mediciones de full a 300k y 1M con 12 hilos "
                  "(provisional)")
NOTES = [
    ("- `peak_rss_mb` es el VmHWM del proceso que mide. En Numba con varios hilos es la suma "
     "de los procesos del pool."),
    ("- `startup_seconds` lo mide cada lenguaje desde un punto distinto (no es comparable "
     "entre lenguajes); `process_seconds` cubre todo, desde lanzar el proceso hasta que termina."),
    ("- Julia usa su `permute_signs` actual (reconstrucción con `sparse`, que ordena); "
     "el resto reconstruye el CSR por conteo."),
]


def load(results: Path, all_commits: bool = False) -> pd.DataFrame:
    df = pd.read_csv(Path(results) / "runs.csv")
    if not all_commits and df.commit.notna().any():
        df = df[df.commit == df.commit.dropna().iloc[-1]]
    return df


def ok_rows(df: pd.DataFrame) -> pd.DataFrame:
    ok = df[df.status == "ok"].copy()
    for column in ("edges", "threads", "seed"):
        ok[column] = ok[column].astype(int)
    return ok


def summary(df: pd.DataFrame) -> pd.DataFrame:
    g = ok_rows(df).groupby(["kernel", "threads", "network", "edges", "impl"]).seconds
    return g.agg(median="median", q25=lambda s: s.quantile(0.25), q75=lambda s: s.quantile(0.75),
                 n="size").reset_index()


def ratios_to_julia(df: pd.DataFrame, threads: int) -> dict[int, dict]:
    """Per size: geometric mean over (network, seed) points of each impl's
    median over Julia's, on points where every impl at that size has a median."""
    ok = ok_rows(df)
    ok = ok[(ok.kernel == DECISION_KERNEL) & (ok.threads == threads)]
    out = {}
    for edges, part in ok.groupby("edges"):
        medians = part.groupby(["network", "seed", "impl"]).seconds.median().unstack("impl")
        complete = medians.dropna()
        if "julia" not in complete or complete.empty:
            continue
        ratio = complete.div(complete["julia"], axis=0)
        out[int(edges)] = {"points": len(complete),
                           "ratios": np.exp(np.log(ratio).mean()).to_dict()}
    return out


def decide(df: pd.DataFrame) -> dict:
    ok = ok_rows(df)
    cl1 = ok[ok.kernel == DECISION_KERNEL]
    full = cl1[cl1.threads == DECISION_THREADS]
    if not set(DECISION_SIZES) <= set(full.edges):
        threads = int(cl1.threads.max()) if not cl1.empty else None
        sizes = ratios_to_julia(df, threads) if threads is not None else {}
        return {"winner": None, "reason": NOT_APPLICABLE, "threads": threads, "sizes": sizes}
    sizes = ratios_to_julia(df, DECISION_THREADS)
    result = {"threads": DECISION_THREADS, "sizes": sizes}
    if not set(DECISION_SIZES) <= set(sizes):
        return {**result, "winner": None,
                "reason": "sin puntos comparables con Julia a 300k y 1M"}
    at = [sizes[e]["ratios"] for e in DECISION_SIZES]

    def everywhere(test) -> bool:
        return all(test(r) for r in at)

    cpp = everywhere(lambda r: "cpp" in r and all(v > 1.5 * r["cpp"]
                                                  for k, v in r.items() if k != "cpp"))
    rust = everywhere(lambda r: "rust" in r and r["rust"] <= 1.5)
    numba = everywhere(lambda r: "numba" in r
                       and r["numba"] < 2 * min(v for k, v in r.items() if k in COMPILED))
    if cpp:
        winner, reason = "cpp", "C++ gana al resto por más de 1,5x en 300k y 1M"
    elif rust:
        worst = max(r["rust"] for r in at)
        winner, reason = "rust", f"Rust a no más de {worst:.2f}x de Julia en 300k y 1M"
    else:
        winner, reason = "julia", "Rust más lento que 1,5x de Julia, sin datos o sin paridad"
    return {**result, "winner": winner, "reason": reason, "numba_candidate": numba}


def cell(row) -> str:
    return f"{row['median']:.3g} [{row.q25:.3g}–{row.q75:.3g}]"


def status_table(df: pd.DataFrame, status: str, title: str) -> list[str]:
    rows = df[df.status == status]
    if rows.empty:
        return []
    columns = ["impl", "network", "edges", "seed", "kernel", "threads"]
    return [f"## {title}", "", rows[columns].to_markdown(index=False), ""]


def decision_lines(d: dict) -> list[str]:
    winner = d["winner"] or "ninguno"
    lines = ["## Regla de decisión", "", f"- Ganador: **{winner}** ({d['reason']})"]
    if "numba_candidate" in d:
        lines.append("- Numba candidato por simplicidad: "
                     f"{'sí' if d['numba_candidate'] else 'no'}")
    if d["sizes"]:
        table = pd.DataFrame({edges: s["ratios"] for edges, s in d["sizes"].items()})
        table.loc["puntos"] = [s["points"] for s in d["sizes"].values()]
        caption = (f"Razón contra Julia en `{DECISION_KERNEL}` con {d['threads']} hilo(s): "
                   "media geométrica sobre (red, semilla) de la razón de medianas.")
        lines += ["", caption, "", table.to_markdown(floatfmt=".3g"), ""]
    return lines


def write(results: Path, all_commits: bool = False) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    results = Path(results)
    df = load(results, all_commits)
    s = summary(df)
    lines = [f"# Reporte: {results.name}", ""]
    if not all_commits and df.commit.notna().any():
        lines += [f"Commit `{df.commit.dropna().iloc[-1]}` (`--all-commits` para mezclarlos).", ""]
    for (kernel, threads), part in s.groupby(["kernel", "threads"]):
        lines += [f"## {kernel}, {threads} hilo(s): mediana [p25–p75] en segundos", ""]
        for network, net in part.groupby("network"):
            table = net.assign(cell=net.apply(cell, axis=1)).pivot(
                index="edges", columns="impl", values="cell").fillna("")
            lines += [f"### {network}", "", table.to_markdown(), ""]
    lines += status_table(df, "timeout", "Timeouts")
    lines += status_table(df, "error", "Errores")
    lines += decision_lines(decide(df))
    lines += ["## Notas", "", *NOTES]
    report = results / "report.md"
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")

    kernels = sorted(s.kernel.unique())
    if not kernels:
        return report
    fig, axes = plt.subplots(1, len(kernels), figsize=(4.5 * len(kernels), 4), squeeze=False)
    impls = sorted(s.impl.unique())
    networks = sorted(s.network.unique())
    colors = {impl: f"C{i}" for i, impl in enumerate(impls)}
    markers = dict(zip(networks, "os^vDP*x", strict=False))
    for ax, kernel in zip(axes[0], kernels, strict=True):
        part = s[(s.kernel == kernel) & (s.threads == s.threads.min())]
        for (impl, network), line in part.groupby(["impl", "network"]):
            ax.loglog(line.edges, line["median"], color=colors[impl],
                      marker=markers.get(network, "o"), alpha=0.8, label=f"{impl} {network}")
        ax.set_title(kernel)
        ax.set_xlabel("aristas")
        ax.set_ylabel("segundos por réplica")
    axes[0][0].legend(fontsize=6, ncol=2)
    fig.tight_layout()
    fig.savefig(results / "scaling.png", dpi=120)
    plt.close(fig)
    return report
