# Data licensing and the commercial question

*Not legal advice. Status as researched on 2026-12-27; terms change, re-check before relying on them.*

BTCRisk is a **non-commercial research project**. This note records why, what would have to change
to charge for the API, and what was and was not verified.

## What the project uses

| Input | Used for | Terms | Commercial use |
|---|---|---|---|
| Binance Vision (`data.binance.vision`, 5-min klines) | realized measures, intraday | Binance Vision Dataset Terms v1.1, CC BY-NC-SA 4.0 | **Excluded**; enterprise licence via `data.licensing@binance.com` |
| Binance public REST (`data-api.binance.vision`, `api.binance.com`) | live tail, spot price | Binance Terms of Use (body not readable when checked) | **Unknown** |
| Coin Metrics Community (daily reference rate) | canonical daily returns | CC BY-NC 4.0 (licence file of the `coinmetrics/data` repo) | **Excluded** by the licence name; no separate terms page was reachable |

The Binance Vision terms forbid redistributing, reselling or hosting the datasets or derivative data feeds,
selling "signals, models or analytics", and integrating them in paid products. Redistributed derivatives must
credit Binance Vision and stay under CC BY-NC-SA. Attribution alone does not make commercial use allowed.
The code is MIT; the data and the derived tables are not.

## Alternatives checked (partial)

| Source | Finding | Confidence |
|---|---|---|
| OKX public data | API agreement (updated 2026-07-28): personal, non-commercial use; written consent to display or resell | page summary |
| Gemini market data | personal/internal and informational use; no resale; no index or benchmark; separate redistribution agreement | page summary |
| CoinGecko | paid plans include a commercial licence (Basic from about USD 29-35/month); redistribution or resale reserved for Enterprise; the pricing page is internally inconsistent | search snippets, confirm in writing |
| Tiingo | business or redistribution licence needed | snippet |
| Coin Metrics paid, Polygon | pricing pages redirect (Talos, massive.com); not read | not verified |
| Coinbase, Kraken, Bitstamp, Bybit, Bitfinex, Kaiko, CoinAPI | not read (blocked or not fetched) | **not verified** |

No source defines how much transformation turns raw data into "derived" data. Publishing only risk
numbers (no raw prices, not enough history to reconstruct them) lowers the practical risk; it does not
remove it. Five-minute history back to 2019 was not verified for any alternative provider.

## If someone wanted to pay for the API

1. Stay free and non-commercial (current state): keep the attribution and the research-use notice.
2. Ask in writing: Binance (`data.licensing@binance.com`) and one aggregator, quoting "derived risk
   numbers served through an API".
3. Switch inputs to a source with a commercial licence, or sign an enterprise licence.
4. Only then build keys, per-key rate limits with shared storage, metering, billing, terms and an
   always-on host (Render's free tier sleeps after 15 minutes).
5. Take legal advice before anything personalised (per-user portfolio VaR with buy/sell language),
   index-like, or used for regulatory capital. A general-circulation, impersonal publication
   (Lowe v. SEC) is the safer shape; EU benchmark rules matter only if the figure is referenced in
   a financial instrument (unverified).

Nobody has asked for the service yet, so none of the engineering in step 4 has been built.
