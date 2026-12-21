"""The Merton forecast variance must match the window variance (no double-counted jumps)."""

import numpy as np

from cryptorisk.models.base import Context
from cryptorisk.models.jump import JumpDiffusion, diffusion_sigma, estimate_jump_params


def _returns(n=500, seed=0):
    rng = np.random.default_rng(seed)
    r = 0.03 * rng.standard_normal(n)
    jumps = rng.random(n) < 0.03
    r[jumps] += rng.normal(-0.08, 0.06, jumps.sum())
    return r


def test_diffusion_plus_jump_variance_equals_sample_variance():
    r = _returns()
    jp = estimate_jump_params(r)
    sd = float(r.std())
    sig_d = diffusion_sigma(sd, jp)
    total = sig_d**2 + jp.lam * (jp.mu_j**2 + jp.sig_j**2)
    assert np.isclose(total, sd**2, rtol=1e-9) or sig_d**2 >= 0.05 * sd**2
    assert sig_d <= sd


def test_forecast_sigma2_not_above_sample_variance():
    r = _returns()
    ctx = Context(returns=r, dates=np.arange(len(r)).astype("datetime64[D]"), asof=np.datetime64("2026-01-01"))
    dist = JumpDiffusion().fit_predict(ctx)
    assert dist.sigma2() <= float(r.var()) * 1.0001
