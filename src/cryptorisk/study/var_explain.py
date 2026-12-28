"""Explain a parametric VaR/ES: components, day-over-day change, shock what-if, narrative.

For a location-scale forecast ``VaR = loc + scale * z`` (GARCH family, EWMA, ...):

* **Components (exact, additive).** ``VaR = loc + scale*z_N + scale*(z - z_N)``: the mean,
  the volatility term at the Gaussian quantile, and the *tail-shape premium* of the fat
  tail over a normal. The same split holds for the ES.
* **Day-over-day change (Shapley, exact).** For ``f = loc + scale*z`` the Shapley values of
  the three factors are ``d_loc``, ``d_scale*(z0+z1)/2`` and ``d_z*(scale0+scale1)/2``;
  they sum to ``VaR_1 - VaR_0`` with no order dependence.
* **Shock what-if (any model).** Replace yesterday's return by a hypothetical one, refit and
  read the VaR: how much of tomorrow's risk is today's move?

Nothing here is a causal claim about the market; it is arithmetic on the model's own forecast.

    python -m cryptorisk.study.var_explain --asset BTC --model GARCH-t
"""

from __future__ import annotations

import argparse
import json

import pandas as pd
from scipy import stats

from cryptorisk.config import repo_root
from cryptorisk.models.base import Context, Model, ParametricDist


def decompose(dist: ParametricDist, alpha: float) -> dict[str, float]:
    """Additive split of VaR and ES into mean, Gaussian-volatility and tail-shape terms."""
    z_n = float(stats.norm.ppf(alpha))
    es_n = float(-stats.norm.pdf(z_n) / alpha)
    var, es = dist.var(alpha), dist.es(alpha)
    out = {
        "var": var, "es": es, "mean": dist.loc, "scale": dist.scale,
        "var_vol": dist.scale * z_n, "var_tail": var - dist.loc - dist.scale * z_n,
        "es_vol": dist.scale * es_n, "es_tail": es - dist.loc - dist.scale * es_n,
    }
    out["var_check"] = out["mean"] + out["var_vol"] + out["var_tail"] - var
    return out


def shapley_change(d0: ParametricDist, d1: ParametricDist, alpha: float) -> dict[str, float]:
    """Exact Shapley attribution of VaR_1 - VaR_0 to (mean, volatility, tail-shape factor z)."""
    z0, z1 = float(d0.z_ppf(alpha)), float(d1.z_ppf(alpha))
    s0, s1 = d0.scale, d1.scale
    parts = {
        "mean": d1.loc - d0.loc,
        "volatility": (s1 - s0) * (z0 + z1) / 2.0,
        "tail_shape": (z1 - z0) * (s0 + s1) / 2.0,
    }
    parts["total"] = d1.var(alpha) - d0.var(alpha)
    return parts


def shock_curve(model: Model, ctx: Context, alpha: float, shocks=(0.0, -0.05, -0.10, 0.05)) -> dict:
    """VaR for tomorrow if yesterday's return had been each value in ``shocks``."""
    out = {}
    for s in shocks:
        r = ctx.returns.copy()
        r[-1] = s
        c = Context(returns=r, dates=ctx.dates, asof=ctx.asof, asset=ctx.asset,
                    realized=ctx.realized, exog=ctx.exog)
        out[float(s)] = float(model.fit_predict(c).var(alpha))
    return out


def narrative(alpha: float, comp: dict[str, float], change: dict[str, float] | None) -> str:
    """Deterministic Spanish text with natural frequencies (no model, no LLM)."""
    days = round(1 / alpha)
    tail_var, tail_es = -comp["var_tail"] * 100, -comp["es_tail"] * 100
    tail_txt = (
        f"la cola gruesa añade {tail_var:.1f} puntos al VaR"
        if tail_var >= 0
        else f"la cola gruesa recorta {abs(tail_var):.1f} puntos del VaR (menos probabilidad moderada que una normal)"
    )
    txt = (f"Este modelo estima que, en 1 de cada {days} días, la pérdida superaría "
           f"{-comp['var'] * 100:.1f}% (VaR). Si eso ocurre, la pérdida media sería de "
           f"{-comp['es'] * 100:.1f}% (ES). Del VaR, {-comp['var_vol'] * 100:.1f} puntos vienen de "
           f"la volatilidad reciente; {tail_txt} y {tail_es:.1f} puntos del ES vienen de la cola.")
    if change is not None:
        d = change["total"] * 100
        main = max(("mean", "volatility", "tail_shape"), key=lambda k: abs(change[k]))
        names = {"mean": "la media", "volatility": "la volatilidad", "tail_shape": "la forma de la cola"}
        txt += (f" Frente a ayer el VaR {'subió' if d < 0 else 'bajó'} {abs(d):.2f} puntos; "
                f"el mayor motor fue {names[main]}.")
    txt += " Es aritmética sobre el pronóstico del modelo, no una predicción ni un consejo de inversión."
    return txt


def main() -> None:
    from cryptorisk.models.registry import all_models

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--asset", default="BTC")
    ap.add_argument("--model", default="GARCH-t")
    ap.add_argument("--alpha", type=float, default=0.025)
    ap.add_argument("--window", type=int, default=500)
    ap.add_argument("--write", action="store_true", help="write data/results/explain_var_<asset>.json")
    a = ap.parse_args()
    model = next(m for m in all_models() if m.name == a.model)
    ph = pd.read_parquet(repo_root() / "data" / "results" / "price_history.parquet")
    ph = ph[ph.asset == a.asset].sort_values("date")
    r = ph["log_return"].dropna().to_numpy(float)
    dates = pd.to_datetime(ph.loc[ph["log_return"].notna(), "date"]).to_numpy()

    def ctx_at(end: int) -> Context:
        return Context(returns=r[end - a.window:end], dates=dates[end - a.window:end],
                       asof=dates[end - 1], asset=a.asset)

    n = len(r)
    d1, d0 = model.fit_predict(ctx_at(n)), model.fit_predict(ctx_at(n - 1))
    if not isinstance(d1, ParametricDist):
        raise SystemExit(f"{a.model} does not return a location-scale forecast; only parametric models are decomposed")
    comp = decompose(d1, a.alpha)
    chg = shapley_change(d0, d1, a.alpha) if isinstance(d0, ParametricDist) else None
    curve = shock_curve(model, ctx_at(n), a.alpha)
    out = {"asset": a.asset, "model": a.model, "alpha": a.alpha, "asof": str(dates[-1])[:10],
           "components": comp, "change_vs_yesterday": chg, "shock_curve": curve,
           "narrative_es": narrative(a.alpha, comp, chg)}
    print(json.dumps(out, indent=2, ensure_ascii=False, default=float))
    if a.write:
        p = repo_root() / "data" / "results" / f"explain_var_{a.asset}.json"
        p.write_text(json.dumps(out, indent=2, ensure_ascii=False, default=float) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
