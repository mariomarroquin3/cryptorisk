"""Recompute headline numbers from the frozen backtests and compare with the frozen tables.

A mismatch is a finding about the study, not a test to loosen: report it, do not
regenerate the table.
"""

import numpy as np
import pandas as pd
import pytest

from cryptorisk.backtest.scoring import fz0_loss
from cryptorisk.config import load_config, repo_root
from cryptorisk.study.run_evaluation import evaluate_coverage

RES = repo_root() / "data" / "results"
pytestmark = pytest.mark.skipif(not (RES / "backtests.parquet").exists(), reason="no results")


@pytest.fixture(scope="module")
def bt():
    d = pd.read_parquet(RES / "backtests.parquet")
    d["date"] = pd.to_datetime(d["date"])
    return d


def test_schema_and_counts(bt):
    assert {"date", "asset", "model", "window", "alpha", "var", "es", "realized", "violation"} <= set(bt.columns)
    n = bt.groupby(["model", "asset", "window", "alpha"]).size()
    assert n.nunique() == 1, "every (model, asset, window, alpha) cell must have the same number of days"
    assert bt["model"].nunique() == 20


def test_coverage_table_recomputes(bt):
    cfg = load_config()
    ev = cfg["evaluation"]
    got = evaluate_coverage(bt, cfg["assets"], ev["test_level"], ev["dq_lags"])
    ref = pd.read_csv(RES / "eval_coverage.csv")
    key = ["asset", "window", "alpha", "model"]
    got = got.sort_values(key).reset_index(drop=True)
    ref = ref.sort_values(key).reset_index(drop=True)
    assert len(got) == len(ref)
    for col in ("n", "hit_rate", "kupiec_p", "chr_ind_p", "chr_cc_p", "dq_p"):
        np.testing.assert_allclose(
            got[col].to_numpy(float), ref[col].to_numpy(float), rtol=1e-8, atol=1e-12, err_msg=col
        )
    assert (got["basel_zone"].fillna("") == ref["basel_zone"].fillna("")).all()


def test_fz0_mean_recomputes_for_one_cell(bt):
    sub = bt[(bt.asset == "BTC") & (bt.window == 500) & (bt.alpha == 0.025)]
    var = sub.pivot_table(index="date", columns="model", values="var")
    es = sub.pivot_table(index="date", columns="model", values="es")
    realized = sub.drop_duplicates("date").set_index("date")["realized"]
    models = sorted(var.dropna(axis=1).columns)
    ok = np.ones(len(var), dtype=bool)
    for m in models:
        v, e = var[m].to_numpy(float), es[m].to_numpy(float)
        ok &= np.isfinite(v) & np.isfinite(e) & (v < 0) & (e < -1e-6)
    idx = var.index[ok]
    ref = pd.read_csv(RES / "eval_fz0_mcs.csv")
    ref = ref[(ref.asset == "BTC") & (ref.window == 500) & (ref.alpha == 0.025)].set_index("model")
    for m in models:
        loss = fz0_loss(realized.loc[idx].to_numpy(float), var.loc[idx, m].to_numpy(float), es.loc[idx, m].to_numpy(float), 0.025)
        np.testing.assert_allclose(loss.mean(), ref.loc[m, "fz0_mean"], rtol=1e-9, err_msg=m)
