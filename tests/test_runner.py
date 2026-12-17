import csv

import pytest
from skb import runner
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


CONFIG = {"mode": "t", "sizes": [500, 1000, 2000], "seeds": [1],
          "networks": [{"name": "planted", "synthetic": True}],
          "impls": ["fast", "slow"], "kernels": ["cl1_replicate"], "threads": [1],
          "reps": 2, "warmup": 1, "timeout": 5}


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
    out = runner.run(CONFIG, tmp_path / "out", tmp_path / "data", paper_data=None)
    with open(out) as f:
        rows = list(csv.DictReader(f))
    slow = [r for r in rows if r["impl"] == "slow"]
    assert [r["status"] for r in slow if r["edges"] == "1000"] == ["timeout"]
    assert not [r for r in slow if r["edges"] == "2000"]
    assert len([r for r in rows if r["impl"] == "fast" and r["status"] == "ok"]) == 6
    assert ("slow", "planted-2000-s1.tsv", "cl1_replicate", 1) not in calls


def test_run_marks_unreachable_sizes_as_too_small(tmp_path, monkeypatch):
    real = runner.ensure_sample

    def fake_ensure(spec, edges, seed, data_dir, paper_data):
        if edges == 1000:
            raise ValueError("largest component has too few edges")
        return real(spec, edges, seed, data_dir, paper_data)

    def fake_measure(impl, graph, kernel, reps, warmup, threads, seed, timeout):
        rows = [{"kernel": kernel, "threads": threads, "rep": 1, "seconds": 0.1,
                 "peak_rss_mb": 5.0}]
        return 0.5, rows, 1.0

    monkeypatch.setattr(runner, "ensure_sample", fake_ensure)
    monkeypatch.setattr(runner, "measure", fake_measure)
    monkeypatch.setattr(runner, "parity_ok", lambda impl: True)
    out = runner.run(CONFIG, tmp_path / "out", tmp_path / "data", paper_data=None)
    with open(out) as f:
        rows = list(csv.DictReader(f))
    small = [r for r in rows if r["status"] == "too_small"]
    assert sorted(r["impl"] for r in small) == ["fast", "slow"]
    assert {r["edges"] for r in small} == {"1000"}
    assert all(r["seconds"] == "" and r["nodes"] == "" for r in small)
    assert len([r for r in rows if r["status"] == "ok"]) == 4


def test_run_records_failed_measurement_and_continues(tmp_path, monkeypatch):
    config = {**CONFIG, "sizes": [500], "impls": ["fast"],
              "kernels": ["leading_eigen", "cl1_replicate"]}

    def fake_measure(impl, graph, kernel, reps, warmup, threads, seed, timeout):
        if kernel == "leading_eigen":
            raise RuntimeError(f"{impl} failed on {graph}:\nboom\ntrace")
        rows = [{"kernel": kernel, "threads": threads, "rep": 1, "seconds": 0.1,
                 "peak_rss_mb": 5.0}]
        return 0.5, rows, 1.0

    monkeypatch.setattr(runner, "measure", fake_measure)
    monkeypatch.setattr(runner, "parity_ok", lambda impl: True)
    out = runner.run(config, tmp_path / "out", tmp_path / "data", paper_data=None)
    with open(out) as f:
        rows = list(csv.DictReader(f))
    assert [(r["kernel"], r["status"]) for r in rows] == [("leading_eigen", "error"),
                                                          ("cl1_replicate", "ok")]
