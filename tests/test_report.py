import pandas as pd
from skb.report import decide, summary


def frame(times):
    rows = []
    for impl, t in times.items():
        for _ in range(3):
            rows.append({"impl": impl, "network": "x", "edges": 1000, "nodes": 100, "seed": 1,
                         "kernel": "cl1_replicate", "threads": 12, "rep": -1, "seconds": t,
                         "status": "ok"})
    return pd.DataFrame(rows)


def test_summary_medians():
    s = summary(frame({"julia": 1.0, "rust": 2.0}))
    assert s.loc[s.impl == "rust", "median"].item() == 2.0


def test_rust_wins_within_one_and_a_half():
    assert decide(frame({"julia": 1.0, "rust": 1.4, "cpp": 1.0, "numba": 5.0}))["winner"] == "rust"


def test_julia_stays_when_rust_is_slower():
    assert decide(frame({"julia": 1.0, "rust": 1.6, "cpp": 0.9, "numba": 5.0}))["winner"] == "julia"


def test_cpp_only_with_a_clear_margin():
    assert decide(frame({"julia": 1.0, "rust": 1.6, "cpp": 0.6, "numba": 5.0}))["winner"] == "cpp"


def test_numba_flagged_when_close():
    assert decide(frame({"julia": 1.0, "rust": 1.0, "cpp": 1.0, "numba": 1.8}))["numba_candidate"]


def test_write_ignores_too_small_rows(tmp_path):
    from skb.report import write

    df = frame({"julia": 1.0, "rust": 1.0})
    small = pd.DataFrame([{"impl": "julia", "network": "y", "edges": 5000, "seed": 1,
                           "status": "too_small"}])
    pd.concat([df, small]).to_csv(tmp_path / "runs.csv", index=False)
    text = write(tmp_path).read_text(encoding="utf-8")
    assert "Timeouts" not in text
    assert "5000" not in text
