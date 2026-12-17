import numpy as np
import pytest
from skb.impls import ROOT, available, call, parse_measure

GRAPH = ROOT / "fixtures" / "graphs" / "planted-1000.tsv"
IMPLS = available()


def measure(impl, kernel, threads, reps):
    args = ["measure", "--graph", str(GRAPH), "--kernel", kernel, "--reps", str(reps),
            "--warmup", "1", "--threads", str(threads), "--seed", "1"]
    return parse_measure(call(impl, args, threads, timeout=600))


def vm_hwm_mb() -> float:
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith("VmHWM:"):
                return int(line.split()[1]) / 1024
    raise RuntimeError("no VmHWM in /proc/self/status")


@pytest.mark.parametrize("kernel", ["cl1_replicate", "pcd_local_search"])
@pytest.mark.parametrize("impl", IMPLS)
def test_threaded_measure_is_one_row(impl, kernel):
    startup, rows = measure(impl, kernel, threads=2, reps=2)
    assert startup >= 0
    assert len(rows) == 1
    assert rows[0]["rep"] == -1 and rows[0]["threads"] == 2
    assert rows[0]["seconds"] > 0 and rows[0]["peak_rss_mb"] > 0


@pytest.mark.parametrize("impl", [i for i in IMPLS if i in ("rust", "cpp")])
def test_rss_is_not_inherited_from_the_parent(impl):
    ballast = np.ones(50_000_000)
    parent = vm_hwm_mb()
    _, rows = measure(impl, "cl1_replicate", threads=1, reps=1)
    assert ballast.sum() == 50_000_000
    assert rows and all(r["peak_rss_mb"] < 0.6 * parent for r in rows)
