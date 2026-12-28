"""Robust Merton jump-diffusion estimation (experimental; not in ``all_models()``).

The plain MLE in :mod:`cryptorisk.models.jump` is weakly identified on 500 daily
observations: with the total variance tied to the sample variance, ``(lam, mu_J, sig_J)``
only control skewness and kurtosis, the likelihood has a flat ridge in ``lam`` vs
``sig_J``, and the optimiser often stops on a hard bound (e.g. ``sig_J = 0.01``).

This estimator keeps the same mixture likelihood and the same variance tie
(``sigma_d^2 = s^2 - lam*(mu_J^2 + sig_J^2)``) but

* works on unconstrained parameters ``(ln lam, mu_J, ln sig_J)``: no hard bounds;
* adds weak log-priors (MAP) that encode what a daily-crypto jump looks like:
  ``ln lam ~ N(ln 0.03, 0.7^2)``, ``mu_J ~ N(0, (2 s)^2)``, ``ln sig_J ~ N(ln 3s, 0.6^2)``;
* bounds the jump share of the variance ``rho = lam*(mu_J^2 + sig_J^2)/s^2 <= RHO_MAX`` with a
  smooth penalty (so the diffusion variance stays positive without a hard check);
* multi-starts (the previous window's solution plus fixed starts) and keeps the best optimum.

The priors are an assumption, not a result: they trade a little bias for stability, and
whether that improves out-of-sample coverage is an empirical question (see
``study.merton_experiment``).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.stats import norm, poisson

from cryptorisk.models.base import Context, EmpiricalDist, PredictiveDist
from cryptorisk.models.jump import _N_MAX, _N_SIM, JumpParams, diffusion_sigma

RHO_MAX = 0.8
_N_GRID = np.arange(_N_MAX + 1)
_STARTS = ((0.03, -2.0, 3.0), (0.05, 0.0, 3.0), (0.01, -4.0, 4.0), (0.10, -1.0, 2.0))  # lam, mu_J/s, sig_J/s


@dataclass(frozen=True)
class RobustFit:
    params: JumpParams
    nll: float
    converged: bool
    jump_share: float
    n_starts: int


def _neg_log_post(theta: np.ndarray, r: np.ndarray, mu0: float, s: float) -> float:
    theta = np.array([np.clip(theta[0], -12.0, 0.0), np.clip(theta[1], -1.0, 1.0), np.clip(theta[2], -8.0, 0.0)])
    lam, mu_j, sig_j = float(np.exp(theta[0])), float(theta[1]), float(np.exp(theta[2]))
    rho = lam * (mu_j**2 + sig_j**2) / s**2
    pen = 0.0
    if rho > RHO_MAX:
        pen = 1e3 * (rho - RHO_MAX) ** 2
        rho = RHO_MAX
    diff_var = s**2 * (1.0 - rho)
    k_bar = np.exp(mu_j + 0.5 * sig_j**2) - 1.0
    mu_n = mu0 - lam * k_bar + _N_GRID * mu_j
    sig_n = np.sqrt(diff_var + _N_GRID * sig_j**2)
    dens = norm.pdf(r[:, None], mu_n[None, :], sig_n[None, :]) @ poisson.pmf(_N_GRID, lam)
    nll = -float(np.sum(np.log(np.maximum(dens, 1e-300))))
    prior = (
        0.5 * ((theta[0] - np.log(0.03)) / 0.7) ** 2
        + 0.5 * (mu_j / (2.0 * s)) ** 2
        + 0.5 * ((theta[2] - np.log(3.0 * s)) / 0.6) ** 2
    )
    return nll + prior + pen


def fit_robust(returns: np.ndarray, prev: JumpParams | None = None) -> RobustFit:
    r = np.asarray(returns, float)
    mu0, s = float(r.mean()), float(r.std())
    starts = [np.array([np.log(lam), m * s, np.log(g * s)]) for lam, m, g in _STARTS]
    if prev is not None:
        starts.insert(0, np.array([np.log(prev.lam), prev.mu_j, np.log(prev.sig_j)]))
    best = None
    for x0 in starts:
        try:
            res = minimize(_neg_log_post, x0, args=(r, mu0, s), method="L-BFGS-B", options={"maxiter": 150})
        except Exception:  # noqa: BLE001
            continue
        if np.isfinite(res.fun) and (best is None or res.fun < best.fun):
            best = res
    if best is None:
        return RobustFit(JumpParams(), float("nan"), False, float("nan"), len(starts))
    lam, mu_j, sig_j = float(np.exp(best.x[0])), float(best.x[1]), float(np.exp(best.x[2]))
    share = lam * (mu_j**2 + sig_j**2) / s**2
    return RobustFit(JumpParams(lam, mu_j, sig_j), float(best.fun), bool(best.success), float(share), len(starts))


class JumpDiffusionRobust:
    """Merton with MAP/multi-start estimation; parameters are refreshed every ``refit_every`` calls
    (warm-started from the previous solution), the sampled forecast every call."""

    name = "Jump-Diffusion-R"

    def __init__(self, seed: int = 0, refit_every: int = 10):
        self.seed = seed
        self.refit_every = refit_every
        self._calls = 0
        self._params: JumpParams | None = None

    def fit_predict(self, ctx: Context) -> PredictiveDist:
        r = ctx.returns
        if self._params is None or self._calls % self.refit_every == 0:
            self._params = fit_robust(r, self._params).params
        self._calls += 1
        jp = self._params
        rng = np.random.default_rng(self.seed)
        mu, sigma = float(r.mean()), diffusion_sigma(float(r.std()), jp)
        eps = rng.standard_normal(_N_SIM)
        n_jumps = rng.poisson(jp.lam, size=_N_SIM)
        jump = np.where(n_jumps > 0, rng.normal(jp.mu_j * n_jumps, jp.sig_j * np.sqrt(np.maximum(n_jumps, 1))), 0.0)
        sim = (mu - jp.lam * jp.k_bar()) + sigma * eps + jump
        total_var = sigma**2 + jp.lam * (jp.mu_j**2 + jp.sig_j**2)
        return EmpiricalDist(sample=sim, sigma2_value=float(total_var))
