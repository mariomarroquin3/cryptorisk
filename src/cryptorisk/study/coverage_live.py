"""Live coverage monitor: honest short-sample VaR coverage tests.

For every (model, asset, alpha) on the days since the frozen sample end
(``data/results/backtests_live.parquet``) it reports

* violations ``x`` of ``n``, the expected ``n*alpha``, and a Clopper-Pearson 95% interval;
* the **exact binomial** Kupiec p-value (the chi-square Kupiec over-rejects when
  ``n*alpha`` is small) next to the asymptotic one;
* Monte-Carlo p-values (Dufour, 2006) for Christoffersen independence and
  conditional coverage: ``(1 + #{sim >= obs}) / (B + 1)`` with ``B`` Bernoulli(alpha) paths;
* the power of the exact test against a hit rate of ``2*alpha`` at this ``n``;
* a binomial-quantile zone (green / amber / red by ``P(X <= x)``) valid for any alpha and window;
* a betting e-process on the hit sequence (mixture of fixed bets), valid under
  continuous monitoring (Ville): ``e_max >= 20`` is an alarm at 5%;
* a ``not enough data`` flag when ``n*alpha < 5`` or ``x < 5``.

Models share the same crash days, so their rejections are strongly correlated:
the summary prints the number flagged next to the number expected by chance and
the mean pairwise overlap of violation days.

    python -m cryptorisk.study.coverage_live
"""

from __future__ import annotations

import argparse
from itertools import combinations

import numpy as np
import pandas as pd
from scipy import stats

from cryptorisk.config import repo_root

LEVEL = 0.05
_BETS = (0.5, 1.0, 2.0, 4.0)  # constant bets lambda; the optimum against 2-3x alpha is ~1-2


def clopper_pearson(x: int, n: int, level: float = 0.95) -> tuple[float, float]:
    a = (1 - level) / 2
    lo = 0.0 if x == 0 else float(stats.beta.ppf(a, x, n - x + 1))
    hi = 1.0 if x == n else float(stats.beta.ppf(1 - a, x + 1, n - x))
    return lo, hi


def exact_p(x: int, n: int, alpha: float) -> float:
    """Two-sided exact binomial p-value for H0: hit rate == alpha."""
    return float(stats.binomtest(int(x), int(n), alpha).pvalue)


def power_vs_double(n: int, alpha: float, level: float = LEVEL) -> float:
    """P(exact two-sided test rejects) when the true hit rate is 2*alpha."""
    xs = np.arange(n + 1)
    # exact two-sided rejection region: outcomes no more likely than the observed under H0
    reject = np.array([stats.binomtest(int(x), n, alpha).pvalue <= level for x in xs])
    return float(stats.binom.pmf(xs, n, min(2 * alpha, 1.0))[reject].sum())


def zone(x: int, n: int, alpha: float) -> str:
    c = float(stats.binom.cdf(x, n, alpha))
    return "green" if c < 0.95 else "amber" if c < 0.9999 else "red"


def _slog(p: np.ndarray) -> np.ndarray:
    return np.log(np.where(p > 0, p, 1.0))


def _lr_batch(v: np.ndarray, alpha: float) -> tuple[np.ndarray, np.ndarray]:
    """Kupiec and independence LR for each row of the 0/1 matrix ``v`` (vectorised)."""
    n = v.shape[1]
    x = v.sum(1).astype(float)
    pi = x / n
    ll0 = (n - x) * _slog(np.full_like(pi, 1 - alpha)) + x * np.log(alpha)
    ll1 = (n - x) * _slog(1 - pi) + x * _slog(pi)
    kup = -2.0 * (ll0 - ll1)
    a, b = v[:, :-1], v[:, 1:]
    n00 = ((a == 0) & (b == 0)).sum(1).astype(float)
    n01 = ((a == 0) & (b == 1)).sum(1).astype(float)
    n10 = ((a == 1) & (b == 0)).sum(1).astype(float)
    n11 = ((a == 1) & (b == 1)).sum(1).astype(float)
    n0, n1 = n00 + n01, n10 + n11
    with np.errstate(divide="ignore", invalid="ignore"):
        pi01 = np.where(n0 > 0, n01 / n0, 0.0)
        pi11 = np.where(n1 > 0, n11 / n1, 0.0)
        pit = (n01 + n11) / (n00 + n01 + n10 + n11)
    ll0i = (n00 + n10) * _slog(1 - pit) + (n01 + n11) * _slog(pit)
    ll1i = n00 * _slog(1 - pi01) + n01 * _slog(pi01) + n10 * _slog(1 - pi11) + n11 * _slog(pi11)
    ind = -2.0 * (ll0i - ll1i)
    ind = np.where((n0 > 0) & (n1 > 0), ind, 0.0)  # degenerate path: no evidence of clustering
    return np.maximum(kup, 0.0), np.maximum(ind, 0.0)


def mc_p_values(v: np.ndarray, alpha: float, B: int = 9999, seed: int = 0) -> tuple[float, float]:
    """Dufour Monte-Carlo p-values for independence and conditional coverage."""
    v = np.asarray(v, dtype=np.int8)
    rng = np.random.default_rng(seed)
    sims = (rng.random((B, v.size)) < alpha).astype(np.int8)
    k_obs, i_obs = _lr_batch(v[None, :], alpha)
    k_sim, i_sim = _lr_batch(sims, alpha)
    p_ind = (1 + np.sum(i_sim >= i_obs[0] - 1e-12)) / (B + 1)
    p_cc = (1 + np.sum(k_sim + i_sim >= k_obs[0] + i_obs[0] - 1e-12)) / (B + 1)
    return float(p_ind), float(p_cc)


def e_process(v: np.ndarray, alpha: float) -> tuple[float, float]:
    """Mixture betting e-process for H0 hit rate == alpha (final and running maximum)."""
    v = np.asarray(v, dtype=float)
    e = np.zeros((len(_BETS), v.size + 1))
    e[:, 0] = 1.0
    for k, lam in enumerate(_BETS):
        if lam * alpha >= 1:  # a miss would make the factor non-positive
            raise ValueError("alpha too large for the fixed bets")
        e[k, 1:] = np.cumprod(1.0 + lam * (v - alpha))
    mix = e.mean(0)
    return float(mix[-1]), float(mix.max())


def analyse(live: pd.DataFrame, *, B: int = 9999, window: int = 500, seed: int = 0) -> pd.DataFrame:
    d = live[live["window"] == window]
    rows = []
    for (model, asset, alpha), g in d.groupby(["model", "asset", "alpha"], observed=True):
        g = g.sort_values("date")
        v = g["violation"].fillna(False).to_numpy(bool).astype(np.int8)
        n, x = int(v.size), int(v.sum())
        lo, hi = clopper_pearson(x, n)
        kup_asym = np.nan
        if 0 < x < n:
            k, _ = _lr_batch(v[None, :], float(alpha))
            kup_asym = float(stats.chi2.sf(k[0], 1))
        p_ind, p_cc = mc_p_values(v, float(alpha), B, seed)
        e_final, e_max = e_process(v, float(alpha))
        rows.append({
            "model": model, "asset": asset, "alpha": float(alpha), "n": n, "x": x,
            "expected": round(n * alpha, 2), "hit_rate": x / n, "cp_lo": lo, "cp_hi": hi,
            "p_exact": exact_p(x, n, float(alpha)), "p_kupiec_asym": kup_asym,
            "p_ind_mc": p_ind, "p_cc_mc": p_cc,
            "power_2x": power_vs_double(n, float(alpha)),
            "enough_data": bool(n * alpha >= 5 and x >= 5),
            "zone": zone(x, n, float(alpha)),
            "e_final": e_final, "e_max": e_max,
        })
    return pd.DataFrame(rows).sort_values(["alpha", "asset", "p_exact"]).reset_index(drop=True)


def overlap(live: pd.DataFrame, *, window: int = 500) -> pd.DataFrame:
    """Mean pairwise Jaccard overlap of violation days across models, per (asset, alpha)."""
    d = live[live["window"] == window]
    out = []
    for (asset, alpha), g in d.groupby(["asset", "alpha"]):
        sets = {
            m: set(h.loc[h["violation"].fillna(False).astype(bool), "date"])
            for m, h in g.groupby("model", observed=True)
        }
        js = [len(a & b) / len(a | b) for a, b in combinations(sets.values(), 2) if a | b]
        out.append({"asset": asset, "alpha": float(alpha), "mean_jaccard": float(np.mean(js)) if js else np.nan})
    return pd.DataFrame(out)


def to_markdown(res: pd.DataFrame, ov: pd.DataFrame, first: str, last: str) -> str:
    L = [f"# Live coverage monitor ({first} .. {last})", "",
         "Exact binomial p-values and Monte-Carlo (Dufour) p-values for independence / conditional "
         "coverage. 'Not enough data' means `n*alpha < 5` or fewer than 5 violations: read the "
         "p-value as exploratory.", ""]
    for alpha, g in res.groupby("alpha"):
        flagged = int(((g["p_exact"] < LEVEL)).sum())
        L += [f"## alpha = {alpha}", "",
              f"n = {int(g['n'].iloc[0])} days, power of the exact test against 2x the nominal rate = "
              f"{g['power_2x'].iloc[0]:.2f}. Flagged at 5%: **{flagged} of {len(g)}** "
              f"(about {LEVEL * len(g):.1f} expected by chance alone; the models share crash days, "
              "so the rejections are close to one piece of evidence).", "",
              "| model | asset | x / exp | hit rate [95% CP] | p exact | p Kupiec asym | p ind MC | p CC MC | zone | e_max | data |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in g.itertuples():
            L.append(
                f"| {r.model} | {r.asset} | {r.x} / {r.expected} | {r.hit_rate:.3f} "
                f"[{r.cp_lo:.3f}, {r.cp_hi:.3f}] | {r.p_exact:.4f} | {r.p_kupiec_asym:.4f} | "
                f"{r.p_ind_mc:.3f} | {r.p_cc_mc:.3f} | {r.zone} | {r.e_max:.1f} | "
                f"{'ok' if r.enough_data else 'not enough data'} |"
            )
        L.append("")
    L += ["## Overlap of violation days (mean pairwise Jaccard across models)", "",
          "| asset | alpha | mean Jaccard |", "|---|---|---|"]
    L += [f"| {r.asset} | {r.alpha} | {r.mean_jaccard:.3f} |" for r in ov.itertuples()]
    L.append("")
    return "\n".join(L)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--B", type=int, default=9999)
    ap.add_argument("--window", type=int, default=500)
    args = ap.parse_args()
    res_dir = repo_root() / "data" / "results"
    live = pd.read_parquet(res_dir / "backtests_live.parquet")
    live["date"] = pd.to_datetime(live["date"])
    res = analyse(live, B=args.B, window=args.window)
    ov = overlap(live, window=args.window)
    first, last = live["date"].min().date(), live["date"].max().date()
    res.to_csv(res_dir / "coverage_live.csv", index=False)
    (res_dir / "coverage_live.md").write_text(to_markdown(res, ov, str(first), str(last)), encoding="utf-8", newline="\n")
    print(f"[coverage_live] {len(res)} cells -> coverage_live.csv / coverage_live.md")


if __name__ == "__main__":
    main()
