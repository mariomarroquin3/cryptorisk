import numpy as np
import pytest

from cryptorisk.models._dist import normal_z, student_t_z
from cryptorisk.models.base import Context, ParametricDist
from cryptorisk.models.ewma import EWMA
from cryptorisk.study.var_explain import decompose, narrative, shapley_change, shock_curve


def _dist(loc, scale, nu=5.0):
    ppf, cdf, es = student_t_z(nu)
    return ParametricDist(loc=loc, scale=scale, z_ppf=ppf, z_cdf=cdf, z_es=es)


@pytest.mark.parametrize("alpha", [0.01, 0.025, 0.05])
def test_components_sum_to_var_and_es(alpha):
    d = _dist(0.001, 0.03)
    c = decompose(d, alpha)
    assert abs(c["var_check"]) < 1e-12
    assert abs(c["mean"] + c["es_vol"] + c["es_tail"] - c["es"]) < 1e-12
    assert c["es_tail"] < 0  # a fat tail always deepens the ES


def test_normal_innovations_have_no_tail_premium():
    ppf, cdf, es = normal_z()
    c = decompose(ParametricDist(loc=0.0, scale=0.02, z_ppf=ppf, z_cdf=cdf, z_es=es), 0.025)
    assert abs(c["var_tail"]) < 1e-12 and abs(c["es_tail"]) < 1e-12


def test_shapley_efficiency_and_symmetry():
    d0, d1 = _dist(0.0005, 0.025, 6.0), _dist(0.0012, 0.034, 4.5)
    s = shapley_change(d0, d1, 0.025)
    assert abs(s["mean"] + s["volatility"] + s["tail_shape"] - s["total"]) < 1e-12
    same = shapley_change(d0, d0, 0.025)
    assert all(abs(v) < 1e-15 for v in same.values())


def test_shock_curve_is_monotone_for_ewma():
    rng = np.random.default_rng(0)
    r = 0.02 * rng.standard_normal(300)
    ctx = Context(returns=r, dates=np.arange(300).astype("datetime64[D]"), asof=np.datetime64("2030-01-01"))
    c = shock_curve(EWMA(), ctx, 0.025, shocks=(0.0, -0.05, -0.10))
    assert c[-0.10] < c[-0.05] < c[0.0] < 0


def test_narrative_uses_natural_frequencies():
    d = _dist(0.0, 0.03)
    txt = narrative(0.025, decompose(d, 0.025), shapley_change(d, _dist(0.0, 0.035), 0.025))
    assert "1 de cada 40 días" in txt and "no una predicción" in txt
