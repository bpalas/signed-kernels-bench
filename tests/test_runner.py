import pytest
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
