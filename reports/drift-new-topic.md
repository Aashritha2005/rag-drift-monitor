# Drift report

- baseline window: **400** events
- current window: **400** events
- covers 2026-12-15T09:00:48+05:30 to 2026-12-15T18:59:17+05:30

## Verdict: ALERT

5 alert, 0 watch, 1 skipped, 3 ok.

| check | family | baseline | current | effect | p | status |
|---|---|---|---|---|---|---|
| `query_length` | traffic | 6.8 | 5.9 | 0.260 | 1.4e-12 | **ALERT** |
| `vocabulary_novelty` | traffic | 0.0% | 25.6% | 0.256 | - | **ALERT** |
| `topic_mix` | traffic | 0.000 | 3.966 | 3.966 | 3.3e-65 | **ALERT** |
| `refusal_rate` | behaviour | 44.2% | 76.5% | 0.323 | 8.4e-21 | **ALERT** |
| `empty_retrieval` | retrieval | 44.2% | 76.5% | 0.323 | 8.4e-21 | **ALERT** |
| `top_page_mix` | retrieval | 0.000 | 0.050 | 0.050 | 2.2e-09 | ok |
| `top_score` | retrieval | - | - | - | - | skipped |
| `latency` | latency | 50 ms | 52 ms | 1.026 | 0.0009 | ok |
| `model_mix` | traffic | - | - | 0.000 | - | ok |

## What each check saw

- `query_length` (400 vs 400 events): mean 6.8 -> 5.9 tokens, median 7 -> 6, histogram distance 0.26
- `vocabulary_novelty` (400 vs 400 events): 25.6% of current query words never appear in the baseline
- `topic_mix` (400 vs 400 events): 46 recurring topics; biggest movers: 'puts' 22%->13%, 'bus' 0%->7%, 'gown' 0%->6%
- `refusal_rate` (400 vs 400 events): refused 44.2% (39%-49%) -> 76.5% (72%-80%); 95% intervals
- `empty_retrieval` (400 vs 400 events): no passage retrieved for 44.2% -> 76.5% of requests
- `top_page_mix` (223 vs 94 events): 21 distinct top pages across both windows, JS=0.050 bits
- `top_score` (0 vs 0 events): no top_score in the log
- `latency` (400 vs 400 events): p50 50 -> 52 ms, p95 67 -> 69 ms (x1.03), KS D=0.137
- `model_mix` (400 vs 400 events): policyfinder-http-hybrid 100%->100%

Effect sizes are in the check's own unit: KS D for distributions, percentage points for rates, bits for the retrieved-page mix, PSI for the model mix. p-values are Fisher exact for rates, two-sample KS for distributions, and a two-sample G-test for the two mix checks; they are corrected across checks with Benjamini-Hochberg at q=0.05.
