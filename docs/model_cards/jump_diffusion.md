# Model card: Jump-Diffusion

**Family:** Discontinuous  
**Idea:** Brownian part plus a compound-Poisson jump component (Merton).

## Out-of-sample scorecard

| asset | a | hit rate | coverage | ES Z2 | ES ok | FZ0 rank | in MCS |
|:--|--:|--:|:--:|--:|:--:|--:|:--:|
| BTC | 0.01 | 0.012 | FAIL | -0.33 | yes | 10/20 | yes |
| BTC | 0.025 | 0.022 | pass | -0.01 | yes | 15/20 | yes |
| ETH | 0.01 | 0.009 | FAIL | -0.05 | yes | 14/20 | yes |
| ETH | 0.025 | 0.021 | FAIL | +0.09 | yes | 18/20 | no |

**Density (Berkowitz):** BTC p=0.089, ETH p=0.118

**Volatility forecast (QLIKE):** BTC rank 13/17 (MZ b=1.23), ETH rank 14/17 (MZ b=1.08)

**Decision layer:** BTC capital $427,609 (m_c 1.50), N* $1,105,228; ETH capital $610,025 (m_c 1.50), N* $751,597

## Known limitations

- Jump intensity and size are constant -- no clustering of jumps.
- VaR/ES come from a fixed-seed Monte-Carlo sample, so a small quantisation error remains.

_The estimator, likelihood and closed-form VaR/ES are in [`../methodology.tex`](../methodology.tex)._
