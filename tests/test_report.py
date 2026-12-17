import pandas as pd
from skb.report import NOT_APPLICABLE, decide, load, summary, write

NETWORKS = ("a", "b")
SEEDS = (1, 2)


def frame(times, sizes=(300_000, 1_000_000), threads=12, networks=NETWORKS, commit="c1"):
    rows = []
    for edges in sizes:
        for network in networks:
            for seed in SEEDS:
                scale = (2.0 if network == "b" else 1.0) * edges / 1e5
                for impl, t in times.items():
                    for rep in range(3):
                        rows.append({"impl": impl, "network": network, "edges": edges,
                                     "nodes": 100, "seed": seed, "kernel": "cl1_replicate",
                                     "threads": threads, "rep": rep, "seconds": t * scale,
                                     "status": "ok", "commit": commit})
    return pd.DataFrame(rows)


def test_summary_is_per_network():
    s = summary(frame({"julia": 1.0, "rust": 2.0}, sizes=(1000,)))
    rust = s[s.impl == "rust"].set_index("network")["median"]
    assert rust["a"] == 0.02 and rust["b"] == 0.04


def test_quick_like_data_is_not_applicable_but_reports_ratios():
    d = decide(frame({"julia": 1.0, "rust": 1.2}, sizes=(10_000, 100_000), threads=1))
    assert d["winner"] is None and d["reason"] == NOT_APPLICABLE
    assert d["threads"] == 1
    assert abs(d["sizes"][100_000]["ratios"]["rust"] - 1.2) < 1e-12


def test_twelve_threads_at_one_size_only_is_not_applicable():
    d = decide(frame({"julia": 1.0, "rust": 1.0}, sizes=(300_000,)))
    assert d["winner"] is None and d["reason"] == NOT_APPLICABLE


def test_rust_wins_within_one_and_a_half():
    d = decide(frame({"julia": 1.0, "rust": 1.4, "cpp": 1.0, "numba": 5.0}))
    assert d["winner"] == "rust" and not d["numba_candidate"]


def test_julia_stays_when_rust_is_slower():
    assert decide(frame({"julia": 1.0, "rust": 1.6, "cpp": 0.9, "numba": 5.0}))["winner"] == "julia"


def test_cpp_only_with_a_clear_margin():
    assert decide(frame({"julia": 1.0, "rust": 1.6, "cpp": 0.6, "numba": 5.0}))["winner"] == "cpp"
    assert decide(frame({"julia": 1.0, "rust": 0.8, "cpp": 0.6}))["winner"] == "rust"


def test_numba_flagged_when_close():
    assert decide(frame({"julia": 1.0, "rust": 1.0, "cpp": 1.0, "numba": 1.8}))["numba_candidate"]


def test_ratios_use_only_points_where_every_impl_has_data():
    df = frame({"julia": 1.0, "rust": 1.2})
    slow_b = (df.impl == "rust") & (df.network == "b")
    df.loc[slow_b, "seconds"] *= 10
    df.loc[slow_b & (df.edges == 1_000_000), "status"] = "timeout"
    d = decide(df)
    assert d["sizes"][1_000_000]["points"] == 2
    assert abs(d["sizes"][1_000_000]["ratios"]["rust"] - 1.2) < 1e-12
    assert d["sizes"][300_000]["points"] == 4
    assert d["winner"] == "julia"


def test_rust_without_any_point_at_one_size_cannot_win():
    df = frame({"julia": 1.0, "rust": 1.0})
    df = df[~((df.impl == "rust") & (df.edges == 1_000_000))]
    d = decide(df)
    assert "rust" not in d["sizes"][1_000_000]["ratios"]
    assert d["winner"] == "julia"


def test_load_keeps_latest_commit_unless_asked(tmp_path):
    pd.concat([frame({"julia": 1.0}, commit="old"),
               frame({"julia": 2.0}, commit="new")]).to_csv(tmp_path / "runs.csv", index=False)
    assert set(load(tmp_path).commit) == {"new"}
    assert set(load(tmp_path, all_commits=True).commit) == {"old", "new"}


def test_write_lists_errors_and_ignores_too_small_rows(tmp_path):
    df = frame({"julia": 1.0, "rust": 1.0}, sizes=(1000,), threads=1)
    extra = pd.DataFrame([
        {"impl": "julia", "network": "y", "edges": 5000, "seed": 1, "status": "too_small",
         "commit": "c1"},
        {"impl": "rust", "network": "a", "edges": 1000, "nodes": 100, "seed": 1,
         "kernel": "leading_eigen", "threads": 1, "status": "error", "commit": "c1"},
    ])
    pd.concat([df, extra]).to_csv(tmp_path / "runs.csv", index=False)
    text = write(tmp_path).read_text(encoding="utf-8")
    assert "Timeouts" not in text
    assert "5000" not in text
    assert "## Errores" in text and "leading_eigen" in text
    assert "### a" in text and "### b" in text
    assert "0.01 [0.01–0.01]" in text
    assert NOT_APPLICABLE in text
    assert (tmp_path / "scaling.png").exists()
