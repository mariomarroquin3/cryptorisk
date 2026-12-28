"""Robust Merton estimator: parameter recovery, no bound-sticking, variance tie."""

import numpy as np
import pytest

from cryptorisk.models.base import Context
from cryptorisk.models.jump_robust import JumpDiffusionRobust, fit_robust
from cryptorisk.study.merton_experiment import at_bound


def _merton(n, seed, lam=0.05, mu_j=-0.05, sig_j=0.06, sd=0.02):
    rng = np.random.default_rng(seed)
    k = rng.poisson(lam, n)
    jumps = np.where(k > 0, rng.normal(mu_j * k, sig_j * np.sqrt(np.maximum(k, 1))), 0.0)
    return sd * rng.standard_normal(n) + jumps


def test_recovers_the_jump_share_on_a_long_sample():
    r = _merton(4000, 0)
    truth = 0.05 * (0.05**2 + 0.06**2) / r.var()
    f = fit_robust(r)
    assert f.converged
    assert 0.5 * truth < f.jump_share < 1.8 * truth


@pytest.mark.parametrize("seed", range(5))
def test_fat_tailed_window_does_not_stick_to_a_bound(seed):
    r = 0.02 * np.random.default_rng(seed).standard_t(4, 500)
    f = fit_robust(r)
    assert f.converged and not at_bound(f.params)
    assert f.jump_share <= 0.8 + 1e-6


def test_warm_start_does_not_worsen_the_optimum():
    r = _merton(500, 3)
    a = fit_robust(r)
    b = fit_robust(r, prev=a.params)
    assert b.nll <= a.nll + 1e-6


def test_model_forecast_is_a_valid_tail_with_matching_variance():
    r = _merton(500, 4)
    ctx = Context(returns=r, dates=np.arange(500).astype("datetime64[D]"), asof=np.datetime64("2030-01-01"))
    d = JumpDiffusionRobust(refit_every=5).fit_predict(ctx)
    assert d.var(0.01) < d.var(0.05) < 0
    assert d.es(0.025) < d.var(0.025)
    assert d.sigma2() <= r.var() * 1.0001
