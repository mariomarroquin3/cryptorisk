"""Merton jump-diffusion (Merton, 1976), V2_PLAN §3.

r = (mu - lam k_bar) + sigma * eps + sum of N ~ Poisson(lam) jumps, each ~
N(mu_j, sig_j^2), with ``mu`` the sample mean of the log-return (no extra
-0.5*sigma^2: that would double-count an Ito correction that does not apply to
an already-fitted log-return mean -- see the fit_predict comment). Parameters
by MLE on the window (vectorized mixture likelihood, ported from v1). The
one-step predictive distribution is an
:class:`EmpiricalDist` over a large Monte-Carlo sample of next-day returns, so
VaR/ES/CDF work at any level; ``sigma2`` is the closed-form total variance.

``sigma`` in the mixture is the *diffusion* s.d.: the window variance minus the jump
variance, sigma_d^2 = s^2 - lam*(mu_j^2 + sig_j^2), so the model variance equals the
sample variance instead of counting the jumps twice (see :func:`diffusion_sigma`).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.stats import norm, poisson

from cryptorisk.models.base import Context, EmpiricalDist, PredictiveDist

_N_MAX = 10
_N_SIM = 20_000
_MIN_DIFF_SHARE = 0.05  # diffusion keeps at least this share of the window variance


@dataclass(frozen=True)
class JumpParams:
    lam: float = 0.03
    mu_j: float = -0.06
    sig_j: float = 0.10

    def k_bar(self) -> float:
        return float(np.exp(self.mu_j + 0.5 * self.sig_j**2) - 1.0)


def diffusion_sigma(sample_sd: float, jp: "JumpParams") -> float:
    """Diffusion s.d. such that diffusion + jump variance equals the sample variance.

    ``sigma_d^2 = s^2 - lam*(mu_j^2 + sig_j^2)``, floored at ``_MIN_DIFF_SHARE * s^2``
    so the diffusion never vanishes."""
    jump_var = jp.lam * (jp.mu_j**2 + jp.sig_j**2)
    return float(np.sqrt(max(sample_sd**2 - jump_var, _MIN_DIFF_SHARE * sample_sd**2)))


def estimate_jump_params(returns: np.ndarray, init: JumpParams | None = None) -> JumpParams:
    r = np.asarray(returns, float)
    mu_base, sig_base = float(r.mean()), float(r.std())
    n_grid = np.arange(_N_MAX + 1)
    init = init or JumpParams()

    def neg_ll(theta):
        lam, mu_j, sig_j = theta
        if lam <= 0 or sig_j <= 0:
            return 1e10
        p_n = poisson.pmf(n_grid, lam)
        k_bar = np.exp(mu_j + 0.5 * sig_j**2) - 1.0
        mu_n = mu_base - lam * k_bar + n_grid * mu_j
        diff_var = sig_base**2 - lam * (mu_j**2 + sig_j**2)
        if diff_var < _MIN_DIFF_SHARE * sig_base**2:
            return 1e10
        sig_n = np.sqrt(diff_var + n_grid * sig_j**2)
        dens = norm.pdf(r[:, None], mu_n[None, :], sig_n[None, :]) @ p_n
        return -float(np.sum(np.log(np.maximum(dens, 1e-300))))

    try:
        res = minimize(
            neg_ll, [init.lam, init.mu_j, init.sig_j], method="L-BFGS-B",
            bounds=[(1e-4, 0.5), (-0.5, 0.1), (0.01, 0.5)], options={"maxiter": 200},
        )
        if res.success:
            return JumpParams(*res.x)
    except Exception:  # noqa: BLE001
        pass
    return init


class JumpDiffusion:
    name = "Jump-Diffusion"

    def __init__(self, seed: int = 0):
        self.seed = seed

    def fit_predict(self, ctx: Context) -> PredictiveDist:
        r = ctx.returns
        jp = estimate_jump_params(r)
        rng = np.random.default_rng(self.seed)
        mu = float(r.mean())
        sigma = diffusion_sigma(float(r.std()), jp)
        k_bar = jp.k_bar()

        eps = rng.standard_normal(_N_SIM)
        n_jumps = rng.poisson(jp.lam, size=_N_SIM)
        jump = np.where(
            n_jumps > 0,
            rng.normal(jp.mu_j * n_jumps, jp.sig_j * np.sqrt(np.maximum(n_jumps, 1))),
            0.0,
        )
        # No extra -0.5*sigma**2 term: `mu` is already the sample mean of the
        # log-return (estimate_jump_params anchors its n=0 mixture component at
        # `mu - lam*k_bar`, not `mu - 0.5*sigma**2 - lam*k_bar`); adding it here
        # would double-count an Ito correction that does not apply to an
        # already-fitted log-return mean.
        sim = (mu - jp.lam * k_bar) + sigma * eps + jump
        total_var = sigma**2 + jp.lam * (jp.mu_j**2 + jp.sig_j**2)
        return EmpiricalDist(sample=sim, sigma2_value=float(total_var))
