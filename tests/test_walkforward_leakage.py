"""No look-ahead: the forecast for day t may depend only on returns before t."""

import numpy as np
import pandas as pd

from cryptorisk.backtest.engine import walk_forward
from cryptorisk.models.base import Context
from cryptorisk.models.ewma import EWMA
from cryptorisk.models.historical import HistoricalSimulation


def _frame(n=700, seed=3):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({
        "date": pd.date_range("2020-01-01", periods=n, freq="D"),
        "log_return": 0.03 * rng.standard_t(5, n),
    })


def test_future_perturbation_does_not_change_past_forecasts():
    df = _frame()
    k = 600
    corrupted = df.copy()
    corrupted.loc[k:, "log_return"] = corrupted.loc[k:, "log_return"] * -37.0 + 0.5
    for model in (HistoricalSimulation(), EWMA()):
        a = walk_forward(df, model, alphas=[0.025], window=300).frame
        b = walk_forward(corrupted, model, alphas=[0.025], window=300).frame
        cut = df["date"].iloc[k]
        pa, pb = a[a.date <= cut], b[b.date <= cut]
        # the forecast made for day k uses returns < k, so it is unchanged too
        np.testing.assert_array_equal(pa["var"].to_numpy(), pb["var"].to_numpy())
        np.testing.assert_array_equal(pa["es"].to_numpy(), pb["es"].to_numpy())


class _Recorder:
    name = "recorder"

    def __init__(self):
        self.calls: list[Context] = []
        self._inner = HistoricalSimulation()

    def fit_predict(self, ctx):
        self.calls.append(ctx)
        return self._inner.fit_predict(ctx)


def test_window_is_the_last_w_returns_before_t():
    df = _frame(n=520)
    w = 300
    rec = _Recorder()
    walk_forward(df, rec, alphas=[0.025], window=w)
    r = df["log_return"].to_numpy()
    assert len(rec.calls) == len(df) - w
    for i, ctx in enumerate(rec.calls):
        t = w + i
        np.testing.assert_array_equal(ctx.returns, r[t - w : t])
        assert ctx.asof == np.datetime64(df["date"].iloc[t - 1])


def test_refit_every_reuses_forecast_between_refits():
    df = _frame(n=420)
    rec = _Recorder()
    walk_forward(df, rec, alphas=[0.025], window=300, refit_every=5)
    assert len(rec.calls) == int(np.ceil((len(df) - 300) / 5))
