# Live coverage monitor (2026-09-11 .. 2026-12-26)

Exact binomial p-values and Monte-Carlo (Dufour) p-values for independence / conditional coverage. 'Not enough data' means `n*alpha < 5` or fewer than 5 violations: read the p-value as exploratory.

## alpha = 0.01

n = 107 days, power of the exact test against 2x the nominal rate = 0.17. Flagged at 5%: **6 of 38** (about 1.9 expected by chance alone; the models share crash days, so the rejections are close to one piece of evidence).

| model | asset | x / exp | hit rate [95% CP] | p exact | p Kupiec asym | p ind MC | p CC MC | zone | e_max | data |
|---|---|---|---|---|---|---|---|---|---|---|
| Jump-Diffusion | BTC | 6 / 1.07 | 0.056 [0.021, 0.118] | 0.0008 | 0.0009 | 0.010 | 0.001 | amber | 155.7 | not enough data |
| EWMA | BTC | 5 / 1.07 | 0.047 [0.015, 0.106] | 0.0046 | 0.0055 | 0.009 | 0.002 | amber | 45.1 | not enough data |
| HS | BTC | 5 / 1.07 | 0.047 [0.015, 0.106] | 0.0046 | 0.0055 | 0.009 | 0.002 | amber | 37.3 | not enough data |
| AWHS | BTC | 4 / 1.07 | 0.037 [0.010, 0.093] | 0.0229 | 0.0289 | 0.009 | 0.008 | amber | 12.0 | not enough data |
| CAViaR-AS | BTC | 4 / 1.07 | 0.037 [0.010, 0.093] | 0.0229 | 0.0289 | 0.009 | 0.008 | amber | 12.0 | not enough data |
| CAViaR-SAV | BTC | 3 / 1.07 | 0.028 [0.006, 0.080] | 0.0927 | 0.1244 | 0.007 | 0.014 | amber | 3.8 | not enough data |
| CAViaR-X-AS | BTC | 3 / 1.07 | 0.028 [0.006, 0.080] | 0.0927 | 0.1244 | 0.093 | 0.093 | amber | 3.8 | not enough data |
| EGARCH-t | BTC | 3 / 1.07 | 0.028 [0.006, 0.080] | 0.0927 | 0.1244 | 0.007 | 0.014 | amber | 3.8 | not enough data |
| GARCH-EVT | BTC | 3 / 1.07 | 0.028 [0.006, 0.080] | 0.0927 | 0.1244 | 0.007 | 0.014 | amber | 3.8 | not enough data |
| GARCH-t | BTC | 3 / 1.07 | 0.028 [0.006, 0.080] | 0.0927 | 0.1244 | 0.007 | 0.014 | amber | 3.8 | not enough data |
| GJR-GARCH-t | BTC | 3 / 1.07 | 0.028 [0.006, 0.080] | 0.0927 | 0.1244 | 0.007 | 0.014 | amber | 3.8 | not enough data |
| HAR-RV | BTC | 3 / 1.07 | 0.028 [0.006, 0.080] | 0.0927 | 0.1244 | 0.093 | 0.093 | amber | 3.8 | not enough data |
| HARQ | BTC | 3 / 1.07 | 0.028 [0.006, 0.080] | 0.0927 | 0.1244 | 0.007 | 0.014 | amber | 3.8 | not enough data |
| LSTM-Vol | BTC | 3 / 1.07 | 0.028 [0.006, 0.080] | 0.0927 | 0.1244 | 0.007 | 0.014 | amber | 3.8 | not enough data |
| RF-QR | BTC | 3 / 1.07 | 0.028 [0.006, 0.080] | 0.0927 | 0.1244 | 0.007 | 0.014 | amber | 3.8 | not enough data |
| Realized-SV | BTC | 3 / 1.07 | 0.028 [0.006, 0.080] | 0.0927 | 0.1244 | 0.007 | 0.014 | amber | 3.8 | not enough data |
| FHS | BTC | 2 / 1.07 | 0.019 [0.002, 0.066] | 0.2901 | 0.4201 | 0.003 | 0.011 | green | 1.4 | not enough data |
| Realized-GARCH | BTC | 2 / 1.07 | 0.019 [0.002, 0.066] | 0.2901 | 0.4201 | 0.003 | 0.011 | green | 1.4 | not enough data |
| GARCH-X | BTC | 1 / 1.07 | 0.009 [0.000, 0.051] | 1.0000 | 0.9452 | 0.648 | 0.992 | green | 1.0 | not enough data |
| EWMA | ETH | 5 / 1.07 | 0.047 [0.015, 0.106] | 0.0046 | 0.0055 | 0.014 | 0.005 | amber | 45.1 | not enough data |
| AWHS | ETH | 3 / 1.07 | 0.028 [0.006, 0.080] | 0.0927 | 0.1244 | 0.093 | 0.093 | amber | 3.8 | not enough data |
| HAR-RV | ETH | 3 / 1.07 | 0.028 [0.006, 0.080] | 0.0927 | 0.1244 | 0.093 | 0.093 | amber | 3.8 | not enough data |
| HARQ | ETH | 3 / 1.07 | 0.028 [0.006, 0.080] | 0.0927 | 0.1244 | 0.093 | 0.093 | amber | 3.1 | not enough data |
| CAViaR-AS | ETH | 2 / 1.07 | 0.019 [0.002, 0.066] | 0.2901 | 0.4201 | 0.280 | 0.624 | green | 1.4 | not enough data |
| CAViaR-X-AS | ETH | 2 / 1.07 | 0.019 [0.002, 0.066] | 0.2901 | 0.4201 | 0.280 | 0.624 | green | 1.4 | not enough data |
| HS | ETH | 2 / 1.07 | 0.019 [0.002, 0.066] | 0.2901 | 0.4201 | 0.280 | 0.624 | green | 1.4 | not enough data |
| Realized-SV | ETH | 2 / 1.07 | 0.019 [0.002, 0.066] | 0.2901 | 0.4201 | 0.280 | 0.624 | green | 1.4 | not enough data |
| CAViaR-SAV | ETH | 1 / 1.07 | 0.009 [0.000, 0.051] | 1.0000 | 0.9452 | 0.648 | 0.992 | green | 1.0 | not enough data |
| EGARCH-t | ETH | 1 / 1.07 | 0.009 [0.000, 0.051] | 1.0000 | 0.9452 | 0.648 | 0.992 | green | 1.0 | not enough data |
| FHS | ETH | 1 / 1.07 | 0.009 [0.000, 0.051] | 1.0000 | 0.9452 | 0.648 | 0.992 | green | 1.0 | not enough data |
| GARCH-EVT | ETH | 1 / 1.07 | 0.009 [0.000, 0.051] | 1.0000 | 0.9452 | 0.648 | 0.992 | green | 1.0 | not enough data |
| GARCH-X | ETH | 1 / 1.07 | 0.009 [0.000, 0.051] | 1.0000 | 0.9452 | 0.648 | 0.992 | green | 1.0 | not enough data |
| GARCH-t | ETH | 1 / 1.07 | 0.009 [0.000, 0.051] | 1.0000 | 0.9452 | 0.648 | 0.992 | green | 1.0 | not enough data |
| GJR-GARCH-t | ETH | 1 / 1.07 | 0.009 [0.000, 0.051] | 1.0000 | 0.9452 | 0.648 | 0.992 | green | 1.0 | not enough data |
| Jump-Diffusion | ETH | 1 / 1.07 | 0.009 [0.000, 0.051] | 1.0000 | 0.9452 | 0.648 | 0.992 | green | 1.0 | not enough data |
| LSTM-Vol | ETH | 1 / 1.07 | 0.009 [0.000, 0.051] | 1.0000 | 0.9452 | 0.648 | 0.992 | green | 1.0 | not enough data |
| RF-QR | ETH | 1 / 1.07 | 0.009 [0.000, 0.051] | 1.0000 | 0.9452 | 0.648 | 0.992 | green | 1.0 | not enough data |
| Realized-GARCH | ETH | 1 / 1.07 | 0.009 [0.000, 0.051] | 1.0000 | 0.9452 | 0.648 | 0.992 | green | 1.0 | not enough data |

## alpha = 0.025

n = 107 days, power of the exact test against 2x the nominal rate = 0.29. Flagged at 5%: **12 of 38** (about 1.9 expected by chance alone; the models share crash days, so the rejections are close to one piece of evidence).

| model | asset | x / exp | hit rate [95% CP] | p exact | p Kupiec asym | p ind MC | p CC MC | zone | e_max | data |
|---|---|---|---|---|---|---|---|---|---|---|
| AWHS | BTC | 8 / 2.68 | 0.075 [0.033, 0.142] | 0.0056 | 0.0075 | 0.019 | 0.002 | amber | 42.7 | not enough data |
| CAViaR-SAV | BTC | 8 / 2.68 | 0.075 [0.033, 0.142] | 0.0056 | 0.0075 | 0.279 | 0.007 | amber | 33.6 | not enough data |
| EWMA | BTC | 8 / 2.68 | 0.075 [0.033, 0.142] | 0.0056 | 0.0075 | 0.019 | 0.002 | amber | 63.0 | not enough data |
| HS | BTC | 8 / 2.68 | 0.075 [0.033, 0.142] | 0.0056 | 0.0075 | 0.001 | 0.000 | amber | 42.7 | not enough data |
| Jump-Diffusion | BTC | 8 / 2.68 | 0.075 [0.033, 0.142] | 0.0056 | 0.0075 | 0.001 | 0.000 | amber | 42.7 | not enough data |
| Realized-GARCH | BTC | 8 / 2.68 | 0.075 [0.033, 0.142] | 0.0056 | 0.0075 | 0.019 | 0.002 | amber | 33.6 | not enough data |
| CAViaR-X-AS | BTC | 7 / 2.68 | 0.065 [0.027, 0.130] | 0.0182 | 0.0254 | 0.095 | 0.024 | amber | 11.4 | not enough data |
| EGARCH-t | BTC | 7 / 2.68 | 0.065 [0.027, 0.130] | 0.0182 | 0.0254 | 0.095 | 0.024 | amber | 13.9 | not enough data |
| GARCH-X | BTC | 7 / 2.68 | 0.065 [0.027, 0.130] | 0.0182 | 0.0254 | 0.018 | 0.003 | amber | 11.4 | not enough data |
| GARCH-t | BTC | 7 / 2.68 | 0.065 [0.027, 0.130] | 0.0182 | 0.0254 | 0.018 | 0.003 | amber | 19.0 | not enough data |
| HAR-RV | BTC | 7 / 2.68 | 0.065 [0.027, 0.130] | 0.0182 | 0.0254 | 0.018 | 0.003 | amber | 19.0 | not enough data |
| HARQ | BTC | 7 / 2.68 | 0.065 [0.027, 0.130] | 0.0182 | 0.0254 | 0.018 | 0.003 | amber | 19.0 | not enough data |
| CAViaR-AS | BTC | 6 / 2.68 | 0.056 [0.021, 0.118] | 0.0524 | 0.0759 | 0.057 | 0.101 | amber | 4.5 | not enough data |
| GJR-GARCH-t | BTC | 6 / 2.68 | 0.056 [0.021, 0.118] | 0.0524 | 0.0759 | 0.057 | 0.101 | amber | 6.7 | not enough data |
| FHS | BTC | 5 / 2.68 | 0.047 [0.015, 0.106] | 0.1975 | 0.1980 | 0.045 | 0.151 | green | 2.7 | not enough data |
| GARCH-EVT | BTC | 5 / 2.68 | 0.047 [0.015, 0.106] | 0.1975 | 0.1980 | 0.045 | 0.151 | green | 2.7 | not enough data |
| LSTM-Vol | BTC | 5 / 2.68 | 0.047 [0.015, 0.106] | 0.1975 | 0.1980 | 0.045 | 0.151 | green | 2.2 | not enough data |
| RF-QR | BTC | 5 / 2.68 | 0.047 [0.015, 0.106] | 0.1975 | 0.1980 | 0.045 | 0.151 | green | 2.7 | not enough data |
| Realized-SV | BTC | 4 / 2.68 | 0.037 [0.010, 0.093] | 0.3461 | 0.4441 | 0.033 | 0.165 | green | 1.3 | not enough data |
| EWMA | ETH | 6 / 2.68 | 0.056 [0.021, 0.118] | 0.0524 | 0.0759 | 0.088 | 0.124 | amber | 6.7 | not enough data |
| GARCH-X | ETH | 6 / 2.68 | 0.056 [0.021, 0.118] | 0.0524 | 0.0759 | 0.088 | 0.124 | amber | 4.5 | not enough data |
| HAR-RV | ETH | 6 / 2.68 | 0.056 [0.021, 0.118] | 0.0524 | 0.0759 | 0.088 | 0.124 | amber | 4.5 | not enough data |
| HARQ | ETH | 6 / 2.68 | 0.056 [0.021, 0.118] | 0.0524 | 0.0759 | 0.088 | 0.124 | amber | 4.5 | not enough data |
| LSTM-Vol | ETH | 6 / 2.68 | 0.056 [0.021, 0.118] | 0.0524 | 0.0759 | 0.057 | 0.101 | amber | 4.5 | not enough data |
| Realized-SV | ETH | 6 / 2.68 | 0.056 [0.021, 0.118] | 0.0524 | 0.0759 | 0.088 | 0.124 | amber | 4.5 | not enough data |
| EGARCH-t | ETH | 5 / 2.68 | 0.047 [0.015, 0.106] | 0.1975 | 0.1980 | 0.154 | 0.224 | green | 2.7 | not enough data |
| GARCH-EVT | ETH | 5 / 2.68 | 0.047 [0.015, 0.106] | 0.1975 | 0.1980 | 0.154 | 0.224 | green | 2.7 | not enough data |
| GARCH-t | ETH | 5 / 2.68 | 0.047 [0.015, 0.106] | 0.1975 | 0.1980 | 0.154 | 0.224 | green | 2.7 | not enough data |
| GJR-GARCH-t | ETH | 5 / 2.68 | 0.047 [0.015, 0.106] | 0.1975 | 0.1980 | 0.154 | 0.224 | green | 2.7 | not enough data |
| Realized-GARCH | ETH | 5 / 2.68 | 0.047 [0.015, 0.106] | 0.1975 | 0.1980 | 0.154 | 0.224 | green | 2.0 | not enough data |
| AWHS | ETH | 4 / 2.68 | 0.037 [0.010, 0.093] | 0.3461 | 0.4441 | 0.278 | 0.532 | green | 1.3 | not enough data |
| CAViaR-SAV | ETH | 4 / 2.68 | 0.037 [0.010, 0.093] | 0.3461 | 0.4441 | 0.278 | 0.532 | green | 1.3 | not enough data |
| FHS | ETH | 4 / 2.68 | 0.037 [0.010, 0.093] | 0.3461 | 0.4441 | 0.278 | 0.532 | green | 1.3 | not enough data |
| HS | ETH | 4 / 2.68 | 0.037 [0.010, 0.093] | 0.3461 | 0.4441 | 0.278 | 0.532 | green | 1.3 | not enough data |
| Jump-Diffusion | ETH | 4 / 2.68 | 0.037 [0.010, 0.093] | 0.3461 | 0.4441 | 0.278 | 0.532 | green | 1.3 | not enough data |
| RF-QR | ETH | 4 / 2.68 | 0.037 [0.010, 0.093] | 0.3461 | 0.4441 | 0.278 | 0.532 | green | 1.3 | not enough data |
| CAViaR-X-AS | ETH | 3 / 2.68 | 0.028 [0.006, 0.080] | 0.7517 | 0.8435 | 0.493 | 0.988 | green | 1.0 | not enough data |
| CAViaR-AS | ETH | 2 / 2.68 | 0.019 [0.002, 0.066] | 1.0000 | 0.6620 | 0.737 | 0.776 | green | 1.0 | not enough data |

## Overlap of violation days (mean pairwise Jaccard across models)

| asset | alpha | mean Jaccard |
|---|---|---|
| BTC | 0.01 | 0.558 |
| BTC | 0.025 | 0.622 |
| ETH | 0.01 | 0.620 |
| ETH | 0.025 | 0.703 |
