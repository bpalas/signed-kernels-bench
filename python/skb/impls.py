"""How to run each implementation. All share the subcommands documented in
the plan (measure, eig, pcd-replay, cl1-stats)."""

from __future__ import annotations

import importlib.util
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
        if impl == "numba":
            ready = importlib.util.find_spec("skb.numba_impl") is not None
        else:
            ready = bool(shutil.which(exe)) or (ROOT / exe).exists()
        if ready:
            found.append(impl)
    return found


def call(impl: str, args: list[str], threads: int = 1, timeout: float | None = None) -> str:
    result = subprocess.run(command(impl, args, threads), check=False, cwd=ROOT,
                            capture_output=True, text=True, timeout=timeout)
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
