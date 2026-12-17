import csv
import time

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
    assert ("slow", "planted-2000-s1-v2.tsv", "cl1_replicate", 1) not in calls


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


def ok_rows(kernel, threads, reps=1):
    return [{"kernel": kernel, "threads": threads, "rep": r, "seconds": 0.1, "peak_rss_mb": 5.0}
            for r in range(1, reps + 1)]


def read_rows(out):
    with open(out) as f:
        return list(csv.DictReader(f))


def test_timeout_keeps_impl_on_other_networks_until_next_size(tmp_path, monkeypatch):
    config = {**CONFIG, "sizes": [500, 1000],
              "networks": [{"name": "a", "synthetic": True}, {"name": "b", "synthetic": True}],
              "kernels": ["leading_eigen", "cl1_replicate"]}
    calls = []

    def fake_measure(impl, graph, kernel, reps, warmup, threads, seed, timeout):
        calls.append((impl, graph.name, kernel))
        if impl == "slow" and graph.name.startswith("a-500-") and kernel == "leading_eigen":
            raise runner.Timeout()
        return 0.5, ok_rows(kernel, threads), 1.0

    monkeypatch.setattr(runner, "measure", fake_measure)
    monkeypatch.setattr(runner, "parity_ok", lambda impl: True)
    rows = read_rows(runner.run(config, tmp_path / "out", tmp_path / "data", paper_data=None))
    slow = [(r["network"], r["edges"], r["kernel"], r["status"]) for r in rows
            if r["impl"] == "slow"]
    assert slow == [("a", "500", "leading_eigen", "timeout"),
                    ("b", "500", "leading_eigen", "ok"),
                    ("b", "500", "cl1_replicate", "ok")]
    assert len([r for r in rows if r["impl"] == "fast" and r["status"] == "ok"]) == 8
    assert not [c for c in calls if c[0] == "slow" and "-1000-" in c[1]]


def test_run_resumes_and_skips_finished_measurements(tmp_path, monkeypatch):
    calls = []
    failing = [True]

    def fake_measure(impl, graph, kernel, reps, warmup, threads, seed, timeout):
        calls.append((impl, graph.name))
        if impl == "slow" and "-1000-" in graph.name and failing[0]:
            raise RuntimeError(f"{impl} failed on {graph}:\nboom")
        return 0.5, ok_rows(kernel, threads), 1.0

    monkeypatch.setattr(runner, "measure", fake_measure)
    monkeypatch.setattr(runner, "parity_ok", lambda impl: True)
    monkeypatch.setattr(runner, "git_commit", lambda: "abc1234")
    out = runner.run(CONFIG, tmp_path / "out", tmp_path / "data", paper_data=None)
    assert len(calls) == 6
    calls.clear()
    failing[0] = False
    runner.run(CONFIG, tmp_path / "out", tmp_path / "data", paper_data=None)
    assert calls == [("slow", "planted-1000-s1-v2.tsv")]
    rows = read_rows(out)
    assert len(rows) == 7
    assert [r["status"] for r in rows if r["impl"] == "slow" and r["edges"] == "1000"] == [
        "error", "ok"]
    calls.clear()
    monkeypatch.setattr(runner, "git_commit", lambda: "def5678")
    runner.run(CONFIG, tmp_path / "out", tmp_path / "data", paper_data=None)
    assert len(calls) == 6


def test_run_skips_known_too_small_points(tmp_path, monkeypatch):
    def fake_ensure(spec, edges, seed, data_dir, paper_data):
        raise ValueError("largest component has too few edges")

    monkeypatch.setattr(runner, "ensure_sample", fake_ensure)
    monkeypatch.setattr(runner, "parity_ok", lambda impl: True)
    monkeypatch.setattr(runner, "git_commit", lambda: "abc1234")
    out = runner.run(CONFIG, tmp_path / "out", tmp_path / "data", paper_data=None)
    runner.run(CONFIG, tmp_path / "out", tmp_path / "data", paper_data=None)
    assert len(read_rows(out)) == 6


def test_run_rejects_runs_csv_with_other_columns(tmp_path, monkeypatch):
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    (out_dir / "runs.csv").write_text("impl,network,edges\njulia,x,10\n")
    monkeypatch.setattr(runner, "parity_ok", lambda impl: True)
    with pytest.raises(SystemExit, match="expected"):
        runner.run(CONFIG, out_dir, tmp_path / "data", paper_data=None)


def test_measure_kills_the_whole_process_group(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "command",
                        lambda impl, args, threads: ["bash", "-c", "sleep 30 & sleep 30"])
    start = time.perf_counter()
    with pytest.raises(runner.Timeout):
        runner.measure("x", tmp_path / "g.tsv", "cl1_replicate", 1, 0, 1, 1, timeout=0.5)
    assert time.perf_counter() - start < 10


def test_measure_reports_unreadable_output_as_error(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "command",
                        lambda impl, args, threads: ["bash", "-c", "echo cl1_replicate,1,1,0.1,5"])
    with pytest.raises(RuntimeError, match="unreadable"):
        runner.measure("x", tmp_path / "g.tsv", "cl1_replicate", 1, 0, 1, 1, timeout=10)
