"""Why did ACI recalibration make FZ0 slightly worse? A read-only diagnostic.

For each (asset, alpha, base model) it joins the frozen raw backtest with the frozen
ACI-wrapped one on the same days and splits the FZ0 loss

    L = 1/(alpha*e) * 1{r <= v} * (r - v)  +  v/e + ln(-e) - 1
        '--------- breach term ---------'     '---- sharpness term ----'

into its two parts, for the raw forecast and for three ACI variants:

* ``aci``       the stored one (VaR and ES both read at the adjusted level);
* ``es_raw``    ACI VaR with the raw ES (the hypothesis that an uncorrected ES hurts);
* ``es_scaled`` ACI VaR with ES = ES_raw * VaR_aci / VaR_raw.

It writes ``data/results/aci_diagnostic.{csv,md}`` (new files); nothing frozen is touched.

    python -m cryptorisk.study.aci_diagnostic
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from cryptorisk.backtest.scoring import fz0_loss
from cryptorisk.config import repo_root

SUFFIX = "+ACI"


def fz0_parts(realized, var, es, alpha: float) -> tuple[np.ndarray, np.ndarray]:
    """(breach term, sharpness term); their sum is :func:`fz0_loss`."""
    r, v, e = (np.asarray(x, float) for x in (realized, var, es))
    e = np.where(e < -1e-12, e, -1e-12)
    breach = (1.0 / (alpha * e)) * (r <= v) * (r - v)
    sharp = v / e + np.log(-e) - 1.0
    return breach, sharp


def diagnose(raw: pd.DataFrame, aci: pd.DataFrame, *, window: int = 500) -> pd.DataFrame:
    rows = []
    aci = aci[aci["window"] == window]
    for (asset, alpha, name), g in aci.groupby(["asset", "alpha", "model"]):
        base = name[: -len(SUFFIX)]
        r = raw[(raw.asset == asset) & (raw.alpha == alpha) & (raw.model == base) & (raw.window == window)]
        m = g.merge(r, on="date", suffixes=("_a", "_r"))
        ok = (m.var_a < 0) & (m.es_a < -1e-6) & (m.var_r < 0) & (m.es_r < -1e-6)
        m = m[ok]
        real = m["realized_r"].to_numpy(float)
        variants = {
            "raw": (m.var_r, m.es_r),
            "aci": (m.var_a, m.es_a),
            "es_raw": (m.var_a, m.es_r),
            "es_scaled": (m.var_a, m.es_r * m.var_a / m.var_r),
        }
        row = {"asset": asset, "alpha": float(alpha), "base_model": base, "n": len(m)}
        for k, (v, e) in variants.items():
            b, s = fz0_parts(real, v.to_numpy(float), e.to_numpy(float), float(alpha))
            row[f"fz0_{k}"] = float((b + s).mean())
            row[f"breach_{k}"] = float(b.mean())
            row[f"sharp_{k}"] = float(s.mean())
        row["hit_raw"] = float((m.violation_r.astype(bool)).mean())
        row["hit_aci"] = float((m.violation_a.astype(bool)).mean())
        row["es_over_var_raw"] = float((m.es_r / m.var_r).mean())
        row["es_over_var_aci"] = float((m.es_a / m.var_a).mean())
        row["delta_fz0"] = row["fz0_aci"] - row["fz0_raw"]
        row["delta_breach"] = row["breach_aci"] - row["breach_raw"]
        row["delta_sharp"] = row["sharp_aci"] - row["sharp_raw"]
        row["best_variant"] = min(("raw", "aci", "es_raw", "es_scaled"), key=lambda k: row[f"fz0_{k}"])
        rows.append(row)
    return pd.DataFrame(rows).sort_values(["alpha", "asset", "base_model"]).reset_index(drop=True)


def to_markdown(d: pd.DataFrame) -> str:
    worse = int((d.delta_fz0 > 0).sum())
    es_help = int((d.fz0_es_scaled < d.fz0_aci).sum())
    L = ["# ACI diagnostic: where does the FZ0 change come from?", "",
         f"ACI is worse than raw in **{worse} of {len(d)}** cells. The stored ACI already reads the ES "
         f"at the adjusted level, and scaling the raw ES by the VaR ratio beats it in only "
         f"**{es_help} of {len(d)}** cells, so an inconsistent ES is not the explanation. Where ACI "
         f"fixes coverage the breach term falls but the sharpness term (a deeper, less sharp VaR) "
         f"rises by more. Lower FZ0 is better; `delta` = ACI minus raw.", "",
         "| asset | alpha | base | n | hit raw | hit ACI | dFZ0 | d breach | d sharp | FZ0 raw | FZ0 ACI | FZ0 es_raw | FZ0 es_scaled | best |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in d.itertuples():
        L.append(
            f"| {r.asset} | {r.alpha} | {r.base_model} | {r.n} | {r.hit_raw:.4f} | {r.hit_aci:.4f} | "
            f"{r.delta_fz0:+.4f} | {r.delta_breach:+.4f} | {r.delta_sharp:+.4f} | {r.fz0_raw:.4f} | "
            f"{r.fz0_aci:.4f} | {r.fz0_es_raw:.4f} | {r.fz0_es_scaled:.4f} | {r.best_variant} |"
        )
    return "\n".join(L) + "\n"


def main() -> None:
    res = repo_root() / "data" / "results"
    raw = pd.read_parquet(res / "backtests.parquet")
    aci = pd.read_parquet(res / "conformal_backtests.parquet")
    d = diagnose(raw, aci)
    d.to_csv(res / "aci_diagnostic.csv", index=False)
    (res / "aci_diagnostic.md").write_text(to_markdown(d), encoding="utf-8", newline="\n")
    print(to_markdown(d))


if __name__ == "__main__":
    main()
