# BTCRisk

A comparative study of volatility / tail-risk models for crypto assets — VaR and
Expected Shortfall for a BTC/ETH treasury position, evaluated **out-of-sample**
and ranked with **statistical significance**.

This is **v2** of the BTC risk project. v1 was a proof of concept (separate
repo); its lessons are folded into [`docs/V2_PLAN.md`](docs/V2_PLAN.md) — the
authoritative scope document — and the model docstrings. Day-to-day commands
are in the [`Makefile`](Makefile) (`make help`) and every knob is in
[`config/study.yaml`](config/study.yaml).

## Status

| Phase | | State |
|---|---|---|
| 0 | Setup — pinned deps, config, CI, test harness | ✅ |
| 1 | Data layer — DuckDB store, ingestion, realized measures, quality checks | ✅ |
| 2 | Models — 20 models + the walk-forward engine | ✅ |
| 3 | **Backtesting battery** — coverage + DQ + Basel, Acerbi–Székely ES, FZ0 loss + **Model Confidence Set**, PIT, vol-forecast eval | ✅ |
| 4 | Sub-periods (calm vs stress) + Giacomini–White CPA + MS-GARCH identification study | ✅ |
| 5 | Decision layer — FRTB ES-IMA capital, position limits, PLA test, perp hedge, estimation-risk band | ✅ |
| 6 | Results report (`docs/results.md`) + 20 model cards + figures | ✅ |
| 7 | Portfolio extension — 4-asset basket (BTC/ETH/SOL/BNB), copula tail dependence | ✅ |
| — | Dashboard — Streamlit risk terminal (live price + VaR/ES band, model comparison, capital, portfolio, regimes) | ✅ |
| — | API — FastAPI read-only REST API over the same outputs, independent of the dashboard | ✅ |
| — | Web — Next.js + TypeScript + Tailwind frontend over the API (its own npm project) | ✅ |
| — | Live extension — a daily GitHub Actions job rolls prices and a live walk-forward forward, leaving the frozen study tables untouched | ✅ |
| — | Explainability — RF-QR / LSTM-Vol diagnostics, why each model's VaR moved, adaptive conformal recalibration | ✅ |
| — | Ops Center — local Streamlit control panel (jobs, data freshness, deploy checks) | ✅ |

Data: BTC & ETH, daily 2018-01 → 2026-09-10 (the study sample), plus **1.8M
5-minute bars** for the realized measures. The out-of-sample period is frozen at
**2019-05-16 → 2026-09-10** (2,674 days per asset); `backtests.parquet` and the
`eval_*` / `decision_*` tables are computed on it and never rewritten. Since
2026-09-11 a daily job extends the data and a *separate* live walk-forward
(`backtests_live.parquet`, 19 models: MS-GARCH only runs offline in R). The
Phase-7 basket adds SOL & BNB daily returns (SOL reference = Coinbase, since it
is not on the CoinMetrics community tier); its joint OOS starts later
(SOL-bound, ~2020-08).

## The 20 models

| Family | Models |
|---|---|
| Non-parametric | Historical Simulation, Age-weighted HS |
| Exponential smoothing | EWMA (RiskMetrics, λ=0.94) |
| Single-regime GARCH | GARCH(1,1)-t, GJR-GARCH-t, EGARCH-t |
| Semiparametric tail | Filtered Historical Simulation, GARCH-EVT (McNeil–Frey) |
| Discontinuous | Merton jump-diffusion |
| Realized-measure | HAR-RV, HARQ, Realized GARCH |
| Stochastic volatility | Realized-SV (Heston-style CIR variance, filtered with a UKF) |
| Exogenous / conditional | GARCH-X, CAViaR-SAV, CAViaR-AS, CAViaR-X-AS |
| Regime-switching | MS-GARCH (2-state, via an R bridge) |
| Machine learning | RF-QR (quantile regression forest), LSTM-Vol (needs `torch`, the `ml` extra) |

Each returns a one-step predictive distribution through a common interface
(`Context` → `PredictiveDist`); a single model-agnostic engine runs the
walk-forward. See `src/cryptorisk/models/base.py` for the interface and `docs/model_cards/` for each model's quirks.

## Quickstart

```bash
python -m venv .venv
.venv/Scripts/python -m pip install -e ".[dev,ml]"

make test          # ~260 known-answer + integration tests
make lint          # ruff

make data          # build the DuckDB store from source APIs   (~30 min)
make msgarch       # MS-GARCH walk-forward in R                 (~20 min, needs R + MSGARCH)
make backtest      # (model × asset × window) grid → data/results/backtests.parquet
make evaluate      # full battery → data/results/eval_*.csv + eval_summary.md
make subperiods    # stress/calm re-eval + Giacomini–White CPA → eval_subperiods.*
make regime-id     # MS-GARCH regime identification from cached preds
make decide        # decision layer → decision_*.csv + decision_summary.md
make explain       # RF-QR importance / ESS diagnostics + LSTM importance → explain_*.csv
make conformal     # adaptive conformal recalibration vs. the raw models → conformal_*
make report        # assemble docs/results.md + docs/model_cards/ + docs/figures/
make portfolio     # 4-asset basket VaR/ES with a copula tail → portfolio_* + docs/portfolio.md

python -m cryptorisk.study.extend_backtests   # roll the live walk-forward forward (the daily job runs this)

.venv/Scripts/python -m pip install -e ".[dashboard]"
make dashboard     # Streamlit risk terminal → http://localhost:8501

.venv/Scripts/python -m pip install -e ".[api]"
make api           # FastAPI REST API → http://localhost:8000/docs

cd web && npm install
make web           # Next.js frontend (needs `make api` running) → http://localhost:3000
make dev           # API + web together → http://localhost:3000
make ops           # local Ops Center (jobs, freshness, deploy checks) → http://127.0.0.1:8502
```

The headline result is the FZ0 ranking + 90% Model Confidence Set per
(asset, α); the full write-up is [`docs/results.md`](docs/results.md), the
mathematics is [`docs/methodology.tex`](docs/methodology.tex).

Requires **Python ≥ 3.12** (dev machine: 3.14) and, for `make msgarch` only, **R
with the `MSGARCH` package**. Dependencies are pinned exactly in
`pyproject.toml`.

## Layout

```
src/cryptorisk/
  config.py       config/study.yaml loader (single source of truth)
  data/           store.py (DuckDB) · ingest/ · realized.py · quality.py
  models/         base.py (interface) · registry.py · one module per family
  backtest/       engine.py (walk-forward) · coverage · es_tests · scoring (FZ0/DM/MCS/GW) · pit
  study/          run_ingest · run_msgarch · run_backtests · run_evaluation · vol_forecast_eval
                  · subperiods · regime_identification · run_decision · run_portfolio · report
                  · run_explain · run_lstm_local · run_conformal
                  · extend_backtests · refresh_price_history · export_price_history
  decision/       capital (ES-IMA) · limits · pnl_attribution (PLA) · hedge · estimation_risk
  portfolio/      marginal (GARCH-t filter) · copula_var (k-dim Gaussian/t/Clayton)
  dashboard/      Streamlit terminal (optional extra: pip install -e ".[dashboard]")
  api/            FastAPI REST API, independent of dashboard/ (optional extra: pip install -e ".[api]")
                  · live_tail.py extends the price snapshot with Binance klines at read time
  ops/            local Ops Center (Streamlit): runs the pipeline as jobs, shows what is stale
web/              Next.js + TypeScript + Tailwind frontend over api/ (its own npm project)
config/study.yaml seed, assets, frozen OOS start, windows, alphas, MCS params, ...
.github/workflows/ ci.yml (lint, tests, web build) · refresh-data.yml (daily live roll-forward)
msgarch/          R script + notes for the MS-GARCH bridge
tests/            one known-answer test per statistical test; test_integration is
                  store-gated
docs/             V2_PLAN.md (scope) · methodology.tex (maths) · results.md +
                  model_cards/ + figures/ (generated) · data_quality.md · portfolio.md
                  · frontend_data_sources.md (where every number in the web app comes from)
```

`src/` layout: `from cryptorisk.backtest.coverage import kupiec_pof`.

## Dashboard

`make dashboard` (after `pip install -e ".[dashboard]"`) launches a Streamlit
terminal at `localhost:8501`:

- **Overview** — live BTC/ETH spot price (polled from Binance, no key) next to
  the FZ0-best model's VaR/ES band, re-fit on demand for a same-session
  forecast; a trailing price chart with the walk-forward VaR/ES cone and
  marked OOS violations.
- **Model Comparison** — FZ0 ranking + 90% MCS, coverage tests, Acerbi–Székely
  ES tests, Giacomini–White CPA, per (asset, α).
- **Portfolio** — the 4-asset basket's FZ0/MCS ranking (copula families vs.
  independence vs. direct univariate models) and live basket composition.
- **Capital & Decision** — the FRTB capital stack (point ES → model-risk
  add-on → estimation-risk add-on), position limits, perp hedge.
- **Regimes** — MS-GARCH crisis probability vs. realized vol, labelled
  in-sample vs. walk-forward per the identification caveat in `docs/results.md`.

Everything is read-only over `data/results/` and the store, except the live
"implied range" ticker, which re-fits the selected model in-session — clearly
badged **LIVE re-fit** vs. **FROZEN backtest** so it's never confused with the
study's own frozen, versioned numbers.

## API

`make api` (after `pip install -e ".[api]"`) launches a read-only FastAPI
server at `localhost:8000` (`/docs` for interactive Swagger), for a custom
frontend or any other consumer:

- **Study tables (frozen):** `/config`, `/models`, `/models/info`,
  `/models/comparison`, `/coverage`, `/es-tests`, `/gw-cpa`, `/backtests`
  (`live=true` appends the live walk-forward), `/capital`, `/estimation-risk`,
  `/limits`, `/hedge`, `/portfolio/eval`, `/portfolio/narrative`,
  `/regimes/{asset}`, `/conformal/summary`, `/conformal/level-path`.
- **Live:** `/price/{asset}`, `/prices/{asset}`, `/forecast/{asset}` (re-fits the
  chosen model; falls back to the last backtest row for models that cannot be
  re-fitted on the host), `/models/latest`, `/live/track-record`,
  `/portfolio/composition`, `/whatif/{asset}` (a hypothetical next-day return),
  `/decision/basel-headroom`, `/decision/breach-distance/{asset}`.
- **Explainability:** `/explain/rf`, `/explain/rf/pdp`, `/explain/lstm`,
  `/explain/lstm/local`, `/explain/var-change/{asset}`.

It's a separate process from the dashboard (no shared code, no Streamlit
import, no DuckDB — it reads only `data/results/`) so either can run without
the other. At read time it extends `price_history.parquet` with the complete
days since the snapshot from Binance 5-minute klines; the day's close is the
reference rate (CoinMetrics / Coinbase) when published, Binance's last bar
otherwise. No auth: it's read-only, so the risk of a public deploy is
availability, not data exposure; restrict `CORS_ORIGINS` to your actual
frontend's origin.

## Web

`web/` is a separate Next.js + TypeScript + Tailwind v4 app (its own
`package.json`, not part of the Python project) — a third front-end over the
`api/` (not the dashboard), for anyone who wants richer, custom visuals than
Streamlit gives out of the box and a stack that's easy to deploy (e.g.
Vercel). The dashboard's five views (Overview, Model Comparison,
Portfolio, Capital & Decision, Regimes) plus **Live Record** (the live
walk-forward's track record), **What-if** (shock tomorrow's return and watch
each model's VaR react) and **Explainability** (per-model calibration, what the
random forest and the LSTM rely on, why each VaR moved since yesterday, adaptive
conformal recalibration); Capital & Decision also shows each model's headroom to
the next Basel zone. Client-rendered via
[SWR](https://swr.vercel.app) polling the API, charted with
[Recharts](https://recharts.org) (bars/areas) and
[`lightweight-charts`](https://tradingview.github.io/lightweight-charts/)
(the Overview page's historical price + VaR/ES band with breach markers,
TradingView's own charting library). The Overview page also plots a 30-day
forward cone (Jump-Diffusion and GARCH-EVT, each compounded exactly to the
horizon rather than sqrt(t)-scaled) and a normal-vs-crisis regime
distribution comparison — both read-only presentation over the same
`/forecast` endpoint, not new study results.

```bash
# start the API first (a separate process, see above)
cd web
npm install
cp .env.example .env.local   # NEXT_PUBLIC_API_BASE_URL, defaults to localhost:8000
npm run dev                   # http://localhost:3000
```

## Deploy

The API (Render, free tier) and the web frontend (Vercel, free tier) deploy
as two independent services from this one repo.

**API → Render:**
1. Push this repo to GitHub (Render deploys from a connected repo).
2. The deployed API reads only `data/results/`, never the (gitignored,
   100+MB) DuckDB store. For a first deploy, run `make price-snapshot` and
   commit the result. Do not re-run it once the live job has started: it
   rebuilds the snapshot from the store, which ends at 2026-09-10, and rolls
   the live days back until the next daily run.
3. In the Render dashboard: **New +** → **Blueprint**, connect the repo.
   Render reads [`render.yaml`](render.yaml) and configures everything
   (`pip install -e ".[api]"`, `uvicorn ... --port $PORT`, `/health` check).
4. Note the deployed URL (`https://<name>.onrender.com`). The free plan
   spins the service down after ~15 min idle — the first request after that
   takes 30-50s to wake it up; that's expected, not a bug.

**Daily refresh:** `.github/workflows/refresh-data.yml` runs at 00:20 UTC
(GitHub often delays it by hours), rolls `price_history.parquet`,
`backtests_live.parquet` and `explain_lstm_local.csv` forward, and pushes the
commit; Render redeploys on the push. The frozen study files are not touched.

**Web → Vercel:**
1. In Vercel: **New Project**, import the same GitHub repo, set **Root
   Directory** to `web/` (Vercel auto-detects Next.js from there).
2. Add env var `NEXT_PUBLIC_API_BASE_URL` = the Render URL from above.
3. Deploy. Note the resulting `https://<project>.vercel.app` URL.
4. Back in Render: set the `CORS_ORIGINS` env var to that Vercel URL
   (Settings → Environment) — the API only accepts browser requests from
   origins listed there. It redeploys automatically on save. The blueprint's
   default is `http://localhost:3000`, so until you change it the browser
   blocks every response from the deployed site.

## Data & reproducibility

- Two independent daily price sources (Binance spot + CoinMetrics reference
  rate) are reconciled; the canonical return series uses the CoinMetrics USD
  reference (Coinbase for SOL). The live extension keeps that convention: the
  day's close comes from the reference rate, with Binance's last 5-minute bar
  as the fallback until it is published. `prices_daily` rows carry a
  `vintage_ts` for point-in-time reads.
- Quality checks (`calendar_gap`, `extreme_return`, `source_divergence`,
  `few_intraday_bars`, …) run after every ingest; known events are explained in
  `config/quality_allowlist.yaml`, and the pipeline fails on any *unexplained*
  flag. See [`docs/data_quality.md`](docs/data_quality.md).
- Everything random takes a seed from `config/study.yaml`. `data/store/*.duckdb`
  is gitignored (rebuild with the `make` targets); `data/results/` **is**
  versioned — the frozen study tables plus the live files the daily job
  updates; the dashboard/API/web all read it, and deploying the API depends on
  it being current (see Deploy above).

### Data sources and terms of use

This is a research project; it is **non-commercial**. The data it builds on has non-commercial licences:

- **Binance Vision** (`data.binance.vision`, 5-minute klines): CC BY-NC-SA 4.0 under the
  [Binance Vision Dataset Terms](https://github.com/binance/binance-public-data/blob/master/TERMS_AND_CONDITIONS.md).
  Commercial use, redistribution of the data or derivative feeds, and selling signals or analytics are not permitted.
  Attribution: market data courtesy of Binance Vision.
- **Coin Metrics Community data** (daily reference rate): CC BY-NC 4.0 (see the
  [coinmetrics/data](https://github.com/coinmetrics/data) repository).

The code is MIT-licensed; the data and derived tables are not. Commercial use of the API or its outputs would need
separate licences from the data providers.
