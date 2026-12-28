"""API contract: the endpoints read the frozen tables faithfully and the route surface is stable.

Uses ``TestClient`` without the lifespan, so no network call is made.
"""

import json
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from cryptorisk.api.app import app
from cryptorisk.config import load_config, repo_root
from cryptorisk.models.registry import all_models

client = TestClient(app)
RES = repo_root() / "data" / "results"
CFG = load_config()
CELLS = [(a, al) for a in CFG["assets"] for al in CFG["alphas"]]
SNAPSHOT = Path(__file__).parent / "openapi_snapshot.json"
needs_results = pytest.mark.skipif(not (RES / "eval_coverage.csv").exists(), reason="no results")


def _surface() -> dict[str, list[str]]:
    paths = app.openapi()["paths"]
    return {
        f"{method.upper()} {path}": sorted(p["name"] for p in op.get("parameters", []))
        for path, item in sorted(paths.items())
        for method, op in item.items()
    }


def test_route_surface_matches_snapshot():
    expected = json.loads(SNAPSHOT.read_text(encoding="utf-8"))
    actual = _surface()
    assert actual == expected, (
        "API routes/parameters changed. If intended, refresh tests/openapi_snapshot.json "
        "(json.dump of the surface in tests/test_api_contract.py::_surface)."
    )


def test_health_and_models():
    assert client.get("/health").json() == {"status": "ok"}
    assert set(client.get("/models").json()) == {m.name for m in all_models()}


@needs_results
@pytest.mark.parametrize(("asset", "alpha"), CELLS)
def test_coverage_endpoint_matches_the_frozen_csv(asset, alpha):
    r = client.get("/coverage", params={"asset": asset, "alpha": alpha})
    assert r.status_code == 200
    got = pd.DataFrame(r.json())
    ref = pd.read_csv(RES / "eval_coverage.csv")
    ref = ref[(ref.asset == asset) & (ref.alpha == alpha)]
    assert len(got) == len(ref) > 0
    merged = got.merge(ref, on=["model", "window"], suffixes=("_api", "_csv"))
    assert len(merged) == len(ref)
    assert (merged["kupiec_p_api"] - merged["kupiec_p_csv"]).abs().max() < 1e-9


@needs_results
@pytest.mark.parametrize(("asset", "alpha"), CELLS)
def test_comparison_is_sorted_by_fz0_rank(asset, alpha):
    r = client.get("/models/comparison", params={"asset": asset, "alpha": alpha})
    assert r.status_code == 200
    ranks = [row["fz0_rank"] for row in r.json()]
    assert ranks == sorted(ranks) and len(ranks) > 0


@pytest.mark.parametrize("path", ["/coverage", "/es-tests", "/models/comparison", "/models/latest"])
def test_rejects_unknown_asset_and_alpha(path):
    assert client.get(path, params={"asset": "DOGE", "alpha": 0.025}).status_code in (400, 404, 422)
    assert client.get(path, params={"asset": "BTC", "alpha": 0.123}).status_code in (400, 404, 422)
    assert client.get(path).status_code == 422
