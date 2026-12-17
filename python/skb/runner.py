from __future__ import annotations

import contextlib
import csv
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

from skb.graph import read_tsv
from skb.impls import ROOT, command, parse_measure
from skb.samples import ensure_sample

COLUMNS = ["impl", "network", "edges", "nodes", "seed", "kernel", "threads", "rep", "seconds",
           "peak_rss_mb", "startup_seconds", "process_seconds", "status", "commit"]
KEY = ["impl", "network", "edges", "seed", "kernel", "threads", "commit"]
FINAL = ("ok", "too_small")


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
    # Own session so a timeout also kills worker processes (Julia, Numba pool).
    proc = subprocess.Popen(command(impl, args, threads), cwd=ROOT, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, text=True, start_new_session=True)
    try:
        stdout, stderr = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(proc.pid, signal.SIGKILL)
        proc.communicate()
        raise Timeout() from exc
    if proc.returncode != 0:
        raise RuntimeError(f"{impl} failed on {graph}:\n{stderr}")
    try:
        startup, rows = parse_measure(stdout)
    except ValueError as exc:
        raise RuntimeError(f"{impl} printed unreadable output on {graph}:\n{exc}") from exc
    return startup, rows, time.perf_counter() - start


def parity_ok(impl: str) -> bool:
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "tests/test_parity.py", "-k", impl, "-q"],
        check=False, cwd=ROOT, capture_output=True, text=True)
    print(result.stdout.strip().splitlines()[-1] if result.stdout else result.stderr, flush=True)
    return result.returncode == 0


def key(row: dict) -> tuple[str, ...]:
    return tuple(str(row.get(k, "")) for k in KEY)


def finished(out: Path) -> set[tuple[str, ...]]:
    if not out.exists() or out.stat().st_size == 0:
        return set()
    with open(out, newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != COLUMNS:
            raise SystemExit(
                f"{out} has columns {reader.fieldnames}, expected {COLUMNS}. "
                "Move it aside or measure into another results directory.")
        return {key(row) for row in reader if row["status"] in FINAL}


def run(config: dict, out_dir: Path, data_dir: Path, paper_data: Path | None) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / "runs.csv"
    done = finished(out)
    commit = git_commit()
    impls = [i for i in config["impls"] if parity_ok(i)]
    dead: set[str] = set()
    new = not out.exists() or out.stat().st_size == 0
    with open(out, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        if new:
            writer.writeheader()
        for edges in config["sizes"]:
            alive = [i for i in impls if i not in dead]
            timed_out: set[str] = set()
            for spec in config["networks"]:
                network = spec["name"]
                stuck: set[str] = set()
                for seed in config["seeds"]:
                    point = {"network": network, "edges": edges, "seed": seed, "commit": commit}
                    small = [{**point, "impl": impl, "status": "too_small"} for impl in alive]
                    if all(key(row) in done for row in small):
                        continue
                    todo = [
                        (impl, threads, kernel)
                        for impl in alive
                        for threads in config["threads"]
                        for kernel in config["kernels"]
                        if key({**point, "impl": impl, "kernel": kernel, "threads": threads})
                        not in done
                    ]
                    if not todo:
                        continue
                    try:
                        graph = ensure_sample(spec, edges, seed, data_dir, paper_data)
                    except ValueError as exc:
                        print(f"[skip] {network} {edges} s{seed}: {exc}", flush=True)
                        writer.writerows(row for row in small if key(row) not in done)
                        f.flush()
                        continue
                    base = {**point, "nodes": read_tsv(graph).n}
                    for impl, threads, kernel in todo:
                        if impl in stuck:
                            continue
                        print(f"[{impl}] {network} {edges} s{seed} {kernel} t{threads}",
                              flush=True)
                        cell = {**base, "impl": impl, "kernel": kernel, "threads": threads}
                        try:
                            startup, rows, wall = measure(
                                impl, graph, kernel, config["reps"], config["warmup"],
                                threads, seed, config["timeout"])
                        except RuntimeError as exc:
                            lines = str(exc).strip().splitlines()
                            print(f"[error] {impl} {kernel} t{threads}: "
                                  f"{lines[1] if len(lines) > 1 else lines[0]}", flush=True)
                            writer.writerow({**cell, "status": "error"})
                        except Timeout:
                            print(f"[timeout] {impl} {network} {edges} s{seed} {kernel} "
                                  f"t{threads}", flush=True)
                            writer.writerow({**cell, "status": "timeout"})
                            stuck.add(impl)
                            timed_out.add(impl)
                        else:
                            for row in rows:
                                writer.writerow({**cell, **row, "status": "ok",
                                                 "startup_seconds": startup,
                                                 "process_seconds": wall})
                        f.flush()
            dead |= timed_out
    return out
