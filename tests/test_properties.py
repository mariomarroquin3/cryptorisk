"""Property-based tests (Hypothesis) for the numerical building blocks."""

import numpy as np
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from hypothesis.extra import numpy as hnp

from cryptorisk.backtest.coverage import christoffersen_independence, kupiec_pof
from cryptorisk.backtest.scoring import fz0_loss
from cryptorisk.models.base import Context
from cryptorisk.models.historical import HistoricalSimulation
from cryptorisk.models.jump import JumpParams, diffusion_sigma

FAST = settings(max_examples=60, deadline=None, suppress_health_check=[HealthCheck.too_slow])
rets = hnp.arrays(
    np.float64, st.integers(60, 400),
    elements=st.floats(-0.3, 0.3, allow_nan=False, allow_infinity=False),
    unique=True,
)


def _ctx(r):
    return Context(returns=r, dates=np.arange(len(r)).astype("datetime64[D]"), asof=np.datetime64("2030-01-01"))


@FAST
@given(rets)
def test_hs_var_es_ordering_and_monotonicity(r):
    d = HistoricalSimulation().fit_predict(_ctx(r))
    assert d.var(0.01) <= d.var(0.05) + 1e-12
    assert d.es(0.025) <= d.var(0.025) + 1e-12


@FAST
@given(rets, st.floats(0.1, 20.0))
def test_hs_scale_equivariance(r, c):
    a = HistoricalSimulation().fit_predict(_ctx(r))
    b = HistoricalSimulation().fit_predict(_ctx(r * c))
    np.testing.assert_allclose(b.var(0.025), c * a.var(0.025), rtol=1e-9, atol=1e-12)


@FAST
@given(
    st.floats(-0.3, 0.3), st.floats(-0.4, -0.01), st.floats(-0.3, -0.01), st.floats(0.005, 0.1),
    st.floats(0.2, 20.0),
)
def test_fz0_loss_is_finite_and_shifts_by_log_scale(r, v, e_gap, alpha, c):
    e = v + e_gap  # ES below VaR
    base = fz0_loss(r, v, e, alpha)
    scaled = fz0_loss(r * c, v * c, e * c, alpha)
    assert np.isfinite(base)
    # common rescaling shifts the loss by ln(c) only (the invariance holds for differences)
    np.testing.assert_allclose(scaled - base, np.log(c), atol=1e-8)


@FAST
@given(st.floats(0.0008, 0.12), st.floats(0.1, 0.5), st.floats(0.005, 0.2), st.floats(0.03, 0.5))
def test_diffusion_variance_never_exceeds_sample_variance(lam, mu_j, sig_j, sd):
    jp = JumpParams(lam=lam, mu_j=-mu_j, sig_j=sig_j)
    sig_d = diffusion_sigma(sd, jp)
    assert 0 < sig_d <= sd + 1e-15
    total = sig_d**2 + lam * (mu_j**2 + sig_j**2)
    assert total <= sd**2 * (1 + 1e-9) or sig_d**2 <= 0.05 * sd**2 * (1 + 1e-9)


@FAST
@given(st.integers(30, 600), st.floats(0.01, 0.1), st.integers(0, 2**31 - 1))
def test_coverage_p_values_are_probabilities(n, alpha, seed):
    v = np.random.default_rng(seed).random(n) < alpha
    for p in (kupiec_pof(v, alpha).p_value, christoffersen_independence(v).p_value):
        assert np.isnan(p) or 0.0 <= p <= 1.0


@settings(max_examples=1, deadline=None)
@given(st.just(0))
def test_kupiec_p_values_are_roughly_uniform_under_h0(_):
    rng = np.random.default_rng(7)
    alpha, n, reps = 0.05, 500, 400
    p = np.array([kupiec_pof(rng.random(n) < alpha, alpha).p_value for _ in range(reps)])
    # a calibrated test rejects ~5% of the time at the 5% level (loose band: discreteness)
    assert 0.02 < (p < 0.05).mean() < 0.10
