"""ACI shadow: the replayed levels must reproduce the frozen level path and be idempotent."""

import numpy as np
import pandas as pd
import pytest

from cryptorisk.config import repo_root
from cryptorisk.study.extend_conformal import replay_levels, seed_state

RES = repo_root() / "data" / "results"


def test_replay_pushes_the_level_down_on_hits_and_up_on_misses_and_clips():
    a = 0.025
    lv = replay_levels(np.array([1, 1, 1, 0, 0, 0]), a)
    assert lv[0] == a and lv[1] < lv[0]          # a hit moves the level down (deeper VaR)
    assert lv[4] > lv[3]                         # a miss moves it up
    assert replay_levels(np.ones(5000), a).min() >= a / 20.0 - 1e-15
    assert replay_levels(np.zeros(100000), a).max() <= 0.2 + 1e-15


@pytest.mark.skipif(not (RES / "conformal_backtests.parquet").exists(), reason="no results")
def test_replay_reproduces_the_stored_level_path():
    frozen = pd.read_parquet(RES / "conformal_backtests.parquet")
    frozen["date"] = pd.to_datetime(frozen["date"])
    path = pd.read_csv(RES / "conformal_level_path.csv", parse_dates=["date"])
    for name, asset, alpha in [("HS+ACI", "BTC", 0.025), ("GARCH-t+ACI", "ETH", 0.01)]:
        g = frozen[(frozen.model == name) & (frozen.asset == asset) & (frozen.alpha == alpha)].sort_values("date")
        lv = replay_levels(g["violation"].astype(float).to_numpy(), alpha)
        replayed = pd.Series(lv[:-1], index=g["date"].to_numpy())  # level used to forecast each date
        p = path[(path.model == name) & (path.asset == asset) & (path.alpha == alpha)]
        # a trace row is stamped with the forecast's asof, i.e. the day before the forecast date
        p = p.assign(forecast_date=p["date"] + pd.Timedelta(days=1))
        common = p[p.forecast_date.isin(replayed.index)]
        assert len(common) > 100
        np.testing.assert_allclose(replayed.loc[common.forecast_date].to_numpy(), common["level"].to_numpy(), rtol=1e-6, atol=1e-9)


@pytest.mark.skipif(not (RES / "conformal_backtests.parquet").exists(), reason="no results")
def test_seed_state_is_one_day_behind_the_last_frozen_forecast():
    frozen = pd.read_parquet(RES / "conformal_backtests.parquet")
    frozen["date"] = pd.to_datetime(frozen["date"])
    st = seed_state(frozen, "HS+ACI", "BTC", [0.025, 0.01])
    last = frozen[(frozen.model == "HS+ACI") & (frozen.asset == "BTC")]["date"].max()
    assert st.last_asof == np.datetime64(last - pd.Timedelta(days=1))
    assert set(st.levels) == {0.025, 0.01} and all(v > 0 for v in st.levels.values())
