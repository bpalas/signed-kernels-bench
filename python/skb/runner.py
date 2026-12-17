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
    result = subprocess.run(["git", "rev-parse", "--short", "HEAD"], check=False, cwd=ROOT,
                            capture_output=True, text=True)
    return result.stdout.strip() or "unknown"


def measure(impl, graph, kernel, reps, warmup, threads, seed, timeout):
    args = ["measure", "--graph", str(graph), "--kernel", kernel, "--reps", str(reps),
            "--warmup", str(warmup), "--threads", str(threads), "--seed", str(seed)]
    start = time.perf_counter()
    try:
        result = subprocess.run(command(impl, args, threads), check=False, cwd=ROOT,
                                capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        raise Timeout() from exc
    if result.returncode != 0:
        raise RuntimeError(f"{impl} failed on {graph}:\n{result.stderr}")
    startup, rows = parse_measure(result.stdout)
    return startup, rows, time.perf_counter() - start


def parity_ok(impl: str) -> bool:
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "tests/test_parity.py", "-k", impl, "-q"],
        check=False, cwd=ROOT, capture_output=True, text=True)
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
                    try:
                        graph = ensure_sample(spec, edges, seed, data_dir, paper_data)
                    except ValueError as exc:
                        print(f"[skip] {spec['name']} {edges} s{seed}: {exc}", flush=True)
                        for impl in impls:
                            writer.writerow({"impl": impl, "network": spec["name"],
                                             "edges": edges, "seed": seed,
                                             "status": "too_small", "commit": commit})
                        f.flush()
                        continue
                    nodes = read_tsv(graph).n
                    base = {"network": spec["name"], "edges": edges, "nodes": nodes, "seed": seed,
                            "commit": commit}
                    for impl in impls:
                        if impl in dead:
                            continue
                        for threads in config["threads"]:
                            for kernel in config["kernels"]:
                                print(f"[{impl}] {spec['name']} {edges} s{seed} {kernel} "
                                      f"t{threads}", flush=True)
                                try:
                                    startup, rows, wall = measure(
                                        impl, graph, kernel, config["reps"], config["warmup"],
                                        threads, seed, config["timeout"])
                                except RuntimeError as exc:
                                    lines = str(exc).strip().splitlines()
                                    print(f"[error] {impl} {kernel} t{threads}: "
                                          f"{lines[1] if len(lines) > 1 else lines[0]}", flush=True)
                                    writer.writerow({**base, "impl": impl, "kernel": kernel,
                                                     "threads": threads, "status": "error"})
                                    f.flush()
                                    continue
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
