"""Live coverage monitor: agreement with the reference tests and basic statistical properties."""

import numpy as np
from scipy import stats

from cryptorisk.backtest.coverage import christoffersen_independence, kupiec_pof
from cryptorisk.study.coverage_live import (
    _lr_batch,
    clopper_pearson,
    e_process,
    exact_p,
    mc_p_values,
    power_vs_double,
    zone,
)


def test_vectorised_lr_matches_reference_tests():
    rng = np.random.default_rng(0)
    alpha = 0.05
    for _ in range(25):
        v = (rng.random(150) < 0.07).astype(np.int8)
        if v.sum() in (0, 150):
            continue
        kup, ind = _lr_batch(v[None, :], alpha)
        assert np.isclose(stats.chi2.sf(kup[0], 1), kupiec_pof(v, alpha).p_value)
        ref = christoffersen_independence(v)
        if np.isfinite(ref.p_value):
            assert np.isclose(stats.chi2.sf(ind[0], 1), ref.p_value)


def test_clopper_pearson_contains_point_and_matches_known_value():
    lo, hi = clopper_pearson(6, 107)
    assert lo < 6 / 107 < hi
    lo0, hi0 = clopper_pearson(0, 100)
    assert lo0 == 0.0 and np.isclose(hi0, 1 - 0.025 ** (1 / 100), atol=1e-6)


def test_exact_p_is_one_at_the_mode_and_small_in_the_tail():
    assert exact_p(1, 107, 0.01) > 0.5
    assert exact_p(6, 107, 0.01) < 0.01


def test_power_grows_with_n_and_matches_literature_scale():
    assert power_vs_double(100, 0.01) < power_vs_double(250, 0.01) < power_vs_double(1000, 0.01)
    assert 0.3 < power_vs_double(250, 0.01) < 0.45  # ~0.38


def test_zone_is_monotone_in_violations():
    order = {"green": 0, "amber": 1, "red": 2}
    zs = [order[zone(x, 250, 0.01)] for x in range(0, 16)]
    assert zs == sorted(zs)
    assert zone(0, 250, 0.01) == "green" and zone(15, 250, 0.01) == "red"


def test_e_process_is_a_fair_game_under_h0_and_grows_under_h1():
    from cryptorisk.study.coverage_live import _BETS

    alpha = 0.025
    for lam in _BETS:  # one-step expectation is exactly 1 for every bet
        assert np.isclose(alpha * (1 + lam * (1 - alpha)) + (1 - alpha) * (1 - lam * alpha), 1.0)
    rng = np.random.default_rng(1)
    n = 250
    h0 = [e_process((rng.random(n) < alpha).astype(float), alpha)[1] for _ in range(1500)]
    assert np.mean(np.array(h0) >= 20) <= 0.05  # Ville: P(sup e >= 20) <= 1/20
    alt = [e_process((rng.random(n) < 3 * alpha).astype(float), alpha)[1] for _ in range(200)]
    assert np.median(alt) > 20


def test_mc_p_values_are_roughly_uniform_under_h0():
    rng = np.random.default_rng(2)
    alpha = 0.05
    ps = np.array([mc_p_values((rng.random(200) < alpha).astype(np.int8), alpha, B=499, seed=i)[1]
                   for i, _ in enumerate(range(120))])
    assert 0.01 < (ps < 0.05).mean() < 0.12
