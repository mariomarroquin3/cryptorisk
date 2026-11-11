import numpy as np
import pandas as pd
import pytest

pytest.importorskip("lightgbm")

from cryptorisk.backtest.engine import walk_forward  # noqa: E402
from cryptorisk.models.base import Context, EmpiricalDist, ParametricDist  # noqa: E402
from cryptorisk.models.lightgbm_vol import LightGbmVol, _qlike_objective  # noqa: E402
from cryptorisk.study.run_lightgbm import summarise  # noqa: E402

ALPHAS = (0.025, 0.01)


def _garch(n: int, seed: int = 0, tail_vol: float | None = None) -> np.ndarray:
    rng = np.random.default_rng(seed)
    h, r = 4e-4, np.empty(n)
    for t in range(n):
        r[t] = np.sqrt(h) * rng.standard_normal()
        h = 2e-5 + 0.12 * r[t] ** 2 + 0.85 * h
    if tail_vol is not None:
        r[-10:] = tail_vol * rng.standard_normal(10)
    return r


def _ctx(r: np.ndarray) -> Context:
    dates = pd.date_range("2022-01-01", periods=r.size).to_numpy()
    return Context(returns=r, dates=dates, asof=dates[-1])


def test_objective_is_the_gradient_of_qlike():
    y, f, eps = np.array([4e-4, 1e-3]), np.array([-7.5, -7.0]), 1e-6
    loss = lambda v: y * np.exp(-v) + v  # noqa: E731
    grad, hess = _qlike_objective(y, f)
    assert np.allclose(grad, (loss(f + eps) - loss(f - eps)) / (2 * eps), atol=1e-5)
    assert np.all(hess > 0)


def test_forecast_is_a_valid_tail_and_deterministic():
    ctx = _ctx(_garch(500))
    d = LightGbmVol().fit_predict(ctx)
    assert isinstance(d, ParametricDist)
    for a in ALPHAS:
        assert d.es(a) < d.var(a) < 0
    assert d.var(0.01) < d.var(0.025)
    assert 0.2 < d.sigma2() / np.var(ctx.returns) < 5
    assert LightGbmVol().fit_predict(ctx).var(0.01) == d.var(0.01)


def test_variance_rises_after_a_turbulent_stretch():
    calm = LightGbmVol().fit_predict(_ctx(_garch(500, seed=1)))
    wild = LightGbmVol().fit_predict(_ctx(_garch(500, seed=1, tail_vol=0.08)))
    assert wild.sigma2() > 2 * calm.sigma2()


def test_short_window_falls_back_to_the_empirical_distribution():
    assert isinstance(LightGbmVol().fit_predict(_ctx(_garch(60))), EmpiricalDist)


def test_explain_shares_sum_to_one():
    ex = LightGbmVol().explain(_ctx(_garch(500)))
    assert len(ex["features"]) == len(ex["importance"])
    assert np.isclose(sum(ex["importance"]), 1.0)


def test_walk_forward_and_summary_against_a_benchmark():
    r = _garch(420, seed=3)
    df = pd.DataFrame({"date": pd.date_range("2022-01-01", periods=r.size), "log_return": r})
    gbm = walk_forward(df, LightGbmVol(n_estimators=30), alphas=list(ALPHAS), window=300).frame
    assert len(gbm) == 120 * len(ALPHAS) and gbm["var"].lt(0).all()
    bench = gbm.assign(model="HS", var=gbm["var"] * 1.5, es=gbm["es"] * 1.5)
    bench["violation"] = bench["realized"] < bench["var"]
    out = summarise(bench, gbm, ["HS", "missing-model"])
    assert set(out["model"]) == {"LightGBM-Vol", "HS"}
    assert out.loc[out["model"] == "HS", "dm_p"].notna().all()
    assert out.loc[out["model"] == "LightGBM-Vol", "n"].eq(120).all()
