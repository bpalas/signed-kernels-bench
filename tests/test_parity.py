"""Every implementation must reproduce the Julia reference in fixtures/."""

import json
import math
from pathlib import Path

import numpy as np
import pytest
from skb.impls import ROOT, available, call_json

FIXTURES = sorted((ROOT / "fixtures").glob("*.json"))
IMPLS = available()


def load(path: Path) -> dict:
    return json.loads(path.read_text())


@pytest.fixture(params=IMPLS)
def impl(request):
    return request.param


@pytest.mark.parametrize("fixture", FIXTURES, ids=lambda p: p.stem)
def test_eig(impl, fixture):
    ref = load(fixture)
    out = call_json(impl, ["eig", "--graph", str(ROOT / "fixtures" / ref["graph"])])
    assert abs(out["value"] - ref["eig"]["value"]) <= 1e-8 * abs(ref["eig"]["value"])
    diff = np.asarray(out["vector"]) - np.asarray(ref["eig"]["vector"])
    assert np.linalg.norm(diff) <= 1e-6


@pytest.mark.parametrize("fixture", FIXTURES, ids=lambda p: p.stem)
def test_pcd_replay(impl, fixture):
    ref = load(fixture)
    out = call_json(impl, ["pcd-replay", "--graph", str(ROOT / "fixtures" / ref["graph"]),
                           "--fixture", str(fixture)])
    assert out["x"] == ref["pcd"]["x"]
    assert math.isclose(out["objective"], ref["pcd"]["objective"], rel_tol=1e-9, abs_tol=1e-9)


@pytest.mark.parametrize("fixture", FIXTURES, ids=lambda p: p.stem)
def test_cl1_distribution(impl, fixture):
    ref = load(fixture)["cl1"]
    out = call_json(impl, ["cl1-stats", "--graph", str(ROOT / "fixtures" / load(fixture)["graph"]),
                           "--reps", str(ref["reps"]), "--seed", "99", "--threads", "1"])
    se = math.sqrt(ref["sd"] ** 2 / ref["reps"] + out["sd"] ** 2 / out["reps"])
    assert abs(out["mean"] - ref["mean"]) < 3 * se + 1e-12
