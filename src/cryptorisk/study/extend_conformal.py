"""ACI recalibration in *shadow* mode on the days since the frozen sample end.

The frozen ACI backtest (``conformal_backtests.parquet``) stops at the sample end. This
continues it on the live days **without storing hidden state**: the adjusted levels at the
sample end are rebuilt exactly by replaying the ACI recursion over the stored violations

    level_{t+1} = clip(level_t + gamma_frac*alpha*(alpha - err_t), alpha/20, 0.2)

and the wrapped models are then run forward. Because the live part is recomputed from the
frozen end every time, the result is idempotent and always equals a full replay.

Writes ``data/results/conformal_live.parquet`` (new; same schema as ``conformal_backtests``).
It is *shadow*: the API serves the raw VaR unless told otherwise, and the raw live rows in
``backtests_live.parquet`` are untouched.

    python -m cryptorisk.study.extend_conformal
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from cryptorisk.backtest.engine import walk_forward
from cryptorisk.config import load_config, repo_root
from cryptorisk.models.conformal import AdaptiveConformal, _AssetState
from cryptorisk.models.registry import all_models
from cryptorisk.study.run_backtests import _normalize_window
from cryptorisk.study.run_conformal import DEFAULT_MODELS, WINDOW

LIVE_FILE = "conformal_live.parquet"
GAMMA_FRAC = 0.05


def replay_levels(violations: np.ndarray, alpha: float, gamma_frac: float = GAMMA_FRAC) -> np.ndarray:
    """Adjusted level *used to forecast* each day, given the 0/1 violation of every forecast.

    ``out[0] = alpha``; ``out[t+1]`` applies the outcome of day ``t``. Length ``n + 1``: the last
    entry is the level for the first day after the series."""
    v = np.asarray(violations, float)
    out = np.empty(v.size + 1)
    out[0] = alpha
    for t in range(v.size):
        out[t + 1] = np.clip(out[t] + gamma_frac * alpha * (alpha - v[t]), alpha / 20.0, 0.2)
    return out


def seed_state(frozen: pd.DataFrame, name: str, asset: str, alphas, gamma_frac: float = GAMMA_FRAC) -> _AssetState:
    """State of ``AdaptiveConformal`` just before the first live forecast.

    The first live call has ``asof = last frozen date``: it applies that day's outcome itself, so
    the state must hold the level used for the last frozen forecast, its VaR and its date - 1."""
    levels, last_var, last_date = {}, {}, None
    for a in alphas:
        g = frozen[(frozen.model == name) & (frozen.asset == asset) & (frozen.alpha == a)].sort_values("date")
        lv = replay_levels(g["violation"].astype(float).to_numpy()[:-1], a, gamma_frac)
        levels[a] = float(lv[-1])
        last_var[a] = float(g["var"].iloc[-1])
        last_date = g["date"].iloc[-1]
    st = _AssetState(levels=levels)
    st.last_asof = np.datetime64(pd.Timestamp(last_date) - pd.Timedelta(days=1))
    st.last_var = last_var
    return st


def _job(hist, model, asset, alphas, start, refit_every, state):
    wrapped = AdaptiveConformal(model, tuple(alphas), gamma_frac=GAMMA_FRAC)
    wrapped._state[asset] = state
    res = walk_forward(hist, wrapped, alphas=alphas, asset=asset, window=WINDOW, oos_start=start, refit_every=refit_every)
    return _normalize_window(res.frame)


def extend(*, n_jobs: int = -1, models=None) -> pd.DataFrame:
    cfg = load_config()
    res_dir = repo_root() / cfg["paths"]["results"]
    alphas = cfg["alphas"]
    frozen = pd.read_parquet(res_dir / "conformal_backtests.parquet")
    frozen["date"] = pd.to_datetime(frozen["date"])
    hist = pd.read_parquet(res_dir / "price_history.parquet")
    hist["date"] = pd.to_datetime(hist["date"])
    by_name = {m.name: m for m in all_models()}
    refit = cfg["walk_forward"]["refit_every"]
    jobs = []
    for asset in cfg["assets"]:
        h = hist[hist.asset == asset].drop(columns="asset").sort_values("date")
        end = frozen[frozen.asset == asset]["date"].max()
        if h["date"].max() <= end:
            continue
        for base in models or DEFAULT_MODELS:
            st = seed_state(frozen, f"{base}+ACI", asset, alphas)
            jobs.append((h, by_name[base], asset, alphas, end + pd.Timedelta(days=1),
                         refit.get(base, refit.get("default", 1)), st))
    if not jobs:
        print("[conformal-live] up to date")
        return pd.DataFrame()
    print(f"[conformal-live] {len(jobs)} runs", flush=True)
    frames = Parallel(n_jobs=n_jobs)(delayed(_job)(*j) for j in jobs)
    out = pd.concat(frames, ignore_index=True)
    out["model"] = out["model"].astype(str).where(out["model"].astype(str).str.endswith("+ACI"), out["model"].astype(str) + "+ACI")
    out.to_parquet(res_dir / LIVE_FILE, index=False)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n-jobs", type=int, default=-1)
    ap.add_argument("--models", nargs="+", default=None)
    args = ap.parse_args()
    out = extend(n_jobs=args.n_jobs, models=args.models)
    if out.empty:
        return
    s = out.groupby(["model", "asset", "alpha"]).agg(n=("violation", "size"), hit=("violation", "mean"))
    print(f"[conformal-live] {len(out):,} rows, last {out['date'].max().date()}")
    print(s.round(4).to_string())


if __name__ == "__main__":
    main()
