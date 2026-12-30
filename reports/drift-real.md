# Drift report

- baseline window: **40** events
- current window: **40** events
- covers 2026-12-15T09:00:00+05:30 to 2026-12-29T04:48:00+05:30

## Verdict: ALERT

4 alert, 0 watch, 2 skipped, 3 ok.

| check | family | baseline | current | effect | p | status |
|---|---|---|---|---|---|---|
| `query_length` | traffic | 7.2 | 7.2 | 0.000 | 1.0000 | ok |
| `vocabulary_novelty` | traffic | 0.0% | 0.0% | 0.000 | - | ok |
| `topic_mix` | traffic | 0.000 | 0.000 | 0.000 | 1.0000 | ok |
| `refusal_rate` | behaviour | 32.5% | 67.5% | 0.350 | 0.0034 | **ALERT** |
| `empty_retrieval` | retrieval | 32.5% | 67.5% | 0.350 | 0.0034 | **ALERT** |
| `top_page_mix` | retrieval | - | - | - | - | skipped |
| `top_score` | retrieval | - | - | - | - | skipped |
| `latency` | latency | 49 ms | 2 ms | 21.557 | 6.1e-19 | **ALERT** |
| `model_mix` | traffic | - | - | 18.419 | - | **ALERT** |

## What each check saw

- `query_length` (40 vs 40 events): mean 7.2 -> 7.2 tokens, median 7 -> 7, histogram distance 0.00
- `vocabulary_novelty` (40 vs 40 events): 0.0% of current query words never appear in the baseline
- `topic_mix` (40 vs 40 events): no topic recurs three times across both windows
- `refusal_rate` (40 vs 40 events): refused 32.5% (20%-48%) -> 67.5% (52%-80%); 95% intervals
- `empty_retrieval` (40 vs 40 events): no passage retrieved for 32.5% -> 67.5% of requests
- `top_page_mix` (27 vs 13 events): needs 30 events per window, has 27 and 13
- `top_score` (0 vs 0 events): no top_score in the log
- `latency` (40 vs 40 events): p50 49 -> 2 ms, p95 58 -> 3 ms (x21.56), KS D=1.000
- `model_mix` (40 vs 40 events): policyfinder-http 0%->100%, policyfinder-http-hybrid 100%->0%

Effect sizes are in the check's own unit: KS D for distributions, percentage points for rates, bits for the retrieved-page mix, PSI for the model mix. p-values are Fisher exact for rates, two-sample KS for distributions, and a two-sample G-test for the two mix checks; they are corrected across checks with Benjamini-Hochberg at q=0.05.
