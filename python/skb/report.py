"""Table, scaling plot and decision rule (spec, 'Regla de decision') from
runs.csv, usable while a run is still writing it."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

COMPILED = ("julia", "rust", "cpp")


def summary(df: pd.DataFrame) -> pd.DataFrame:
    ok = df[df.status == "ok"]
    g = ok.groupby(["kernel", "threads", "edges", "impl"]).seconds
    return g.agg(median="median", q25=lambda s: s.quantile(0.25), q75=lambda s: s.quantile(0.75),
                 n="size").reset_index()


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
    note = ("Julia usa su `permute_signs` actual (reconstrucción con `sparse`, que ordena); "
            "el resto reconstruye el CSR por conteo.")
    lines += ["", note]
    report = results / "report.md"
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    kernels = sorted(s.kernel.unique())
    fig, axes = plt.subplots(1, len(kernels), figsize=(4.5 * len(kernels), 4), squeeze=False)
    for ax, kernel in zip(axes[0], kernels, strict=True):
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
