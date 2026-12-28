"""Experiment: does the robust Merton estimator fix the bound-sticking, and does it help coverage?

Writes only to ``data/experiments/`` (new); the frozen tables are read, never written.

1. **Estimation diagnostics** on rolling 500-day windows (every ``--step`` days): share of
   fits that stick to a bound of the plain MLE, share with a positive mean jump (economically
   odd for crash risk), median day-to-day change of the parameters.
2. **Walk-forward** of ``Jump-Diffusion-R`` (window 500, same OOS start as the study) and a
   comparison with the frozen ``Jump-Diffusion`` rows: hit rate, Kupiec, Christoffersen CC,
   FZ0 and a Diebold-Mariano test on the paired FZ0 losses.

    python -m cryptorisk.study.merton_experiment
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from cryptorisk.backtest.coverage import christoffersen_cc, kupiec_pof
from cryptorisk.backtest.engine import walk_forward
from cryptorisk.backtest.scoring import diebold_mariano, fz0_loss
from cryptorisk.config import load_config, repo_root
from cryptorisk.models.jump import estimate_jump_params
from cryptorisk.models.jump_robust import JumpDiffusionRobust, fit_robust


def at_bound(p) -> bool:
    """Whether a parameter vector sits on a bound of the plain MLE (within 5%)."""
    return bool(p.sig_j <= 0.0105 or p.lam >= 0.475 or p.lam <= 1.05e-4 or p.mu_j >= 0.095 or p.mu_j <= -0.475)


def estimation_diagnostics(r: np.ndarray, *, step: int = 20, window: int = 500) -> pd.DataFrame:
    rows, prev_o, prev_r = [], None, None
    for end in range(window, len(r) + 1, step):
        w = r[end - window:end]
        o = estimate_jump_params(w)
        f = fit_robust(w, prev_r)
        rows.append({
            "end": end, "old_at_bound": at_bound(o), "rob_at_bound": at_bound(f.params),
            "old_pos_mu_j": bool(o.mu_j > 0), "rob_pos_mu_j": bool(f.params.mu_j > 0),
            "old_lam": o.lam, "old_mu_j": o.mu_j, "old_sig_j": o.sig_j,
            "rob_lam": f.params.lam, "rob_mu_j": f.params.mu_j, "rob_sig_j": f.params.sig_j,
            "rob_jump_share": f.jump_share, "rob_converged": f.converged,
            "d_old_sig_j": np.nan if prev_o is None else abs(o.sig_j - prev_o.sig_j) / max(prev_o.sig_j, 1e-9),
            "d_rob_sig_j": np.nan if prev_r is None else abs(f.params.sig_j - prev_r.sig_j) / prev_r.sig_j,
        })
        prev_o, prev_r = o, f.params
    return pd.DataFrame(rows)


def compare(frozen: pd.DataFrame, robust: pd.DataFrame, asset: str, alpha: float) -> dict:
    a = frozen[(frozen.model == "Jump-Diffusion") & (frozen.asset == asset) & (frozen.alpha == alpha) & (frozen.window == 500)]
    b = robust[(robust.asset == asset) & (robust.alpha == alpha)]
    m = a.merge(b, on="date", suffixes=("_old", "_rob"))
    m = m[(m.var_old < 0) & (m.es_old < -1e-6) & (m.var_rob < 0) & (m.es_rob < -1e-6)]
    real = m["realized_old"].to_numpy(float)
    l_old = fz0_loss(real, m.var_old, m.es_old, alpha)
    l_rob = fz0_loss(real, m.var_rob, m.es_rob, alpha)
    dm = diebold_mariano(l_rob, l_old)
    out = {"asset": asset, "alpha": alpha, "n": len(m), "fz0_old": float(l_old.mean()), "fz0_rob": float(l_rob.mean()),
           "dm_stat": dm.statistic, "dm_p": dm.p_value}
    for tag, col in (("old", "violation_old"), ("rob", "violation_rob")):
        v = m[col].astype(bool).to_numpy()
        out[f"hit_{tag}"] = float(v.mean())
        out[f"kupiec_p_{tag}"] = kupiec_pof(v, alpha).p_value
        out[f"cc_p_{tag}"] = christoffersen_cc(v, alpha).p_value
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--step", type=int, default=20)
    ap.add_argument("--skip-walkforward", action="store_true")
    args = ap.parse_args()
    cfg = load_config()
    res = repo_root() / "data" / "results"
    out_dir = repo_root() / "data" / "experiments"
    out_dir.mkdir(parents=True, exist_ok=True)
    ph = pd.read_parquet(res / "price_history.parquet")
    ph["date"] = pd.to_datetime(ph["date"])
    frozen = pd.read_parquet(res / "backtests.parquet")
    frozen["date"] = pd.to_datetime(frozen["date"])
    end = frozen["date"].max()

    diag, summ, frames = [], [], []
    for asset in cfg["assets"]:
        h = ph[(ph.asset == asset) & (ph.date <= end)].sort_values("date")
        r = h["log_return"].dropna().to_numpy(float)
        d = estimation_diagnostics(r, step=args.step)
        d.insert(0, "asset", asset)
        diag.append(d)
        if args.skip_walkforward:
            continue
        df = h[["date", "log_return"]].copy()
        wf = walk_forward(df, JumpDiffusionRobust(), alphas=cfg["alphas"], asset=asset, window=500,
                          oos_start=cfg["sample"]["oos_start"]).frame
        frames.append(wf)
        for a in cfg["alphas"]:
            summ.append(compare(frozen, wf, asset, a))
    D = pd.concat(diag)
    D.to_csv(out_dir / "merton_estimation_diagnostics.csv", index=False)
    g = D.groupby("asset").agg(
        old_at_bound=("old_at_bound", "mean"), rob_at_bound=("rob_at_bound", "mean"),
        old_pos_mu_j=("old_pos_mu_j", "mean"), rob_pos_mu_j=("rob_pos_mu_j", "mean"),
        rob_converged=("rob_converged", "mean"),
        med_d_sig_j_old=("d_old_sig_j", "median"), med_d_sig_j_rob=("d_rob_sig_j", "median"),
    )
    print(g.round(3).to_string())
    if frames:
        pd.concat(frames).to_parquet(out_dir / "merton_robust_backtests.parquet", index=False)
        S = pd.DataFrame(summ)
        S.to_csv(out_dir / "merton_robust_vs_frozen.csv", index=False)
        print(S.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
