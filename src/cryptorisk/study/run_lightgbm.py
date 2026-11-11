"""Does gradient boosting beat the suite's models? LightGBM-Vol on the study's battery.

Runs the walk-forward for :class:`cryptorisk.models.lightgbm_vol.LightGbmVol` on the
frozen sample (rolling 500-day window, daily refit) and compares it, on the same days,
with models already in ``backtests.parquet``:

* ``lightgbm_backtests.parquet`` - the walk-forward (same schema as backtests)
* ``lightgbm_summary.csv``       - per (asset, alpha, model): hit rate, Kupiec /
                                   Christoffersen / DQ p-values, mean FZ0, and for each
                                   benchmark a Diebold-Mariano test of
                                   FZ0(LightGBM-Vol) - FZ0(benchmark)

LightGBM-Vol is an extension, not one of the study's twenty models: nothing here touches
the frozen study tables or the model registry.

    python -m cryptorisk.study.run_lightgbm
    python -m cryptorisk.study.run_lightgbm --assets BTC --benchmarks RF-QR HAR-RV
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from cryptorisk.backtest.engine import walk_forward
from cryptorisk.backtest.scoring import diebold_mariano
from cryptorisk.config import load_config, repo_root
from cryptorisk.models.lightgbm_vol import LightGbmVol
from cryptorisk.study.run_backtests import _load_returns, _normalize_window
from cryptorisk.study.run_conformal import _stats

DEFAULT_BENCHMARKS = ["RF-QR", "LSTM-Vol", "GARCH-t", "HAR-RV", "Realized-SV", "HS"]
WINDOW = 500


def _job(df, asset, alphas, oos_start):
    res = walk_forward(
        df, LightGbmVol(), alphas=alphas, asset=asset, window=WINDOW, oos_start=oos_start, refit_every=1
    )
    return _normalize_window(res.frame)


def summarise(
    raw: pd.DataFrame, gbm: pd.DataFrame, benchmarks: list[str], dq_lags: int = 4
) -> pd.DataFrame:
    """One LightGBM-Vol row and one row per benchmark for each (asset, alpha). Benchmark
    rows carry the DM test on the days both models have (negative ``dm_fz0_diff`` =
    LightGBM-Vol scores better)."""
    rows = []
    for (asset, alpha), g in gbm.groupby(["asset", "alpha"], observed=True):
        g = g.sort_values("date")
        s = _stats(g, alpha, dq_lags)
        rows.append({"asset": asset, "alpha": alpha, "model": g["model"].iloc[0],
                     **{k: v for k, v in s.items() if k != "_loss"}})
        for name in benchmarks:
            b = raw[(raw["asset"] == asset) & (raw["alpha"] == alpha) & (raw["model"] == name)]
            common = np.intersect1d(b["date"].to_numpy(), g["date"].to_numpy())
            b = b[b["date"].isin(common)].sort_values("date")
            gc = g[g["date"].isin(common)]
            if b.empty or len(b) != len(gc):
                continue
            s_b, s_g = _stats(b, alpha, dq_lags), _stats(gc, alpha, dq_lags)
            dm = diebold_mariano(s_g["_loss"], s_b["_loss"])
            rows.append({"asset": asset, "alpha": alpha, "model": name,
                         **{k: v for k, v in s_b.items() if k != "_loss"},
                         "dm_fz0_diff": dm.mean_diff, "dm_p": dm.p_value})
    return pd.DataFrame(rows)


def main() -> None:
    cfg = load_config()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--assets", nargs="+", default=cfg["assets"])
    ap.add_argument("--benchmarks", nargs="+", default=DEFAULT_BENCHMARKS)
    ap.add_argument("--n-jobs", type=int, default=-1)
    ap.add_argument("--db", default=str(repo_root() / cfg["paths"]["store"]))
    args = ap.parse_args()

    alphas = cfg["alphas"]
    oos_start = cfg["sample"]["oos_start"]
    frames = Parallel(n_jobs=args.n_jobs, verbose=5)(
        delayed(_job)(_load_returns(args.db, a), a, alphas, oos_start) for a in args.assets
    )
    gbm = pd.concat(frames, ignore_index=True)

    res_dir = repo_root() / cfg["paths"]["results"]
    raw = pd.read_parquet(res_dir / "backtests.parquet")
    raw = raw[raw["window"] == WINDOW]
    gbm.to_parquet(res_dir / "lightgbm_backtests.parquet", index=False)
    summary = summarise(raw, gbm, args.benchmarks, cfg["evaluation"]["dq_lags"])
    summary.to_csv(res_dir / "lightgbm_summary.csv", index=False)
    print(summary.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
