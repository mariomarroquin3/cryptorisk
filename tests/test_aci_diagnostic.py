import numpy as np
import pandas as pd

from cryptorisk.backtest.scoring import fz0_loss
from cryptorisk.study.aci_diagnostic import diagnose, fz0_parts


def test_parts_sum_to_fz0_loss():
    rng = np.random.default_rng(0)
    r = rng.normal(0, 0.03, 500)
    v = np.full(500, -0.05)
    e = np.full(500, -0.07)
    b, s = fz0_parts(r, v, e, 0.025)
    np.testing.assert_allclose(b + s, fz0_loss(r, v, e, 0.025), rtol=1e-12)
    assert (b >= 0).all()


def _frame(model, var, es, r):
    n = len(r)
    return pd.DataFrame({
        "date": pd.date_range("2020-01-01", periods=n), "asset": "BTC", "model": model, "window": 500,
        "alpha": 0.025, "var": var, "es": es, "realized": r, "violation": r < var,
    })


def test_identical_aci_and_raw_gives_zero_delta():
    rng = np.random.default_rng(1)
    r = rng.normal(0, 0.03, 300)
    raw = _frame("HS", np.full(300, -0.05), np.full(300, -0.07), r)
    aci = _frame("HS+ACI", np.full(300, -0.05), np.full(300, -0.07), r)
    d = diagnose(raw, aci)
    assert len(d) == 1 and abs(d.delta_fz0.iloc[0]) < 1e-12
    assert abs(d.fz0_es_scaled.iloc[0] - d.fz0_raw.iloc[0]) < 1e-12
