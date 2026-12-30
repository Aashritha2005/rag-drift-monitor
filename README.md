# RAG Drift Monitor

A monitor for a retrieval-augmented assistant that answers two questions with evidence instead of a dashboard nobody reads:

1. **Is the traffic changing?** Students start asking about things the handbooks do not cover, or the mix of questions moves, and the evaluation set stops describing real users.
2. **Did a change make it worse?** Two runs over the same questions, compared as a paired experiment, with a p-value and the smallest change the sample could even detect.

Built for [Campus Policy Finder](https://github.com/Aashritha2005/Enterprise-AI-Knowledge-Assistant), the FastAPI service that answers questions about college rules and cites the PDF page. It runs on the standard library alone, with no model download and no API key.

```
$ python -m ragmon compare --before data/runs/run-policyfinder-hybrid.json \
                           --after  data/runs/run-policyfinder-bm25.json

# Regression report

- before: `policyfinder-http-hybrid`, Campus Policy Finder service, default hybrid mode (BM25 + bge-small dense), port 8078
- after: `policyfinder-http`, Campus Policy Finder service, RETRIEVAL_MODE=bm25, port 8077
- scope: all questions, 40 paired questions

## Verdict: ALERT

| | before | after | change |
|---|---|---|---|
| end to end | 24/40 (60.0%) | 14/40 (35.0%) | -25.0% |
| answered (answerable questions) | 83.3% | 33.3% | -50.0% |

- paired difference: **-25.0%**, 95% bootstrap interval [-42.5%, -7.5%]
- McNemar exact on the 16 questions that changed: **p = 0.0213** (13 broke, 3 fixed)
- answer-rate change: McNemar p = 0.0007
- with 40 questions, this test can only reliably detect a change of about **27%** (80% power, alpha 0.05, unpaired approximation; the pairing makes the real threshold smaller, so read this as a ceiling). A smaller change is not evidence of no change.
```

Those two runs are real: the same service, the same 40 questions, once with hybrid retrieval and once switched to keyword-only. The regression is the one the eval harness found by hand; this tool is what would have caught it in CI.

## Why a monitor and not a dashboard

A dashboard shows numbers. The two things that go wrong with numbers like these:

- **Reading noise as a result.** A 40-question evaluation moves by several points between runs that changed nothing. Comparing two percentages as if they were independent overstates the evidence, because the same questions were asked both times. Every comparison here is paired, item by item, and reported with an exact McNemar test and a bootstrap interval.
- **Reading a result as nothing.** The opposite mistake, and the more common one after a bad night: "no significant change" is stated where the sample could never have shown one. So every report prints the minimum detectable effect next to the verdict.

## What it checks

`ragmon drift` compares two windows of a query log. Nine checks, each with a sample size, an effect size and, where a test exists, a p-value:

| check | family | question | test | effect |
|---|---|---|---|---|
| `query_length` | traffic | are questions getting longer or shorter? | G-test on a histogram | histogram distance |
| `vocabulary_novelty` | traffic | are people asking about words the old traffic never used? | none (descriptive) | share of unseen words |
| `topic_mix` | traffic | has the mix of topics moved? | G-test on topic counts | PSI |
| `refusal_rate` | behaviour | is it saying "I couldn't find this" more often? | Fisher exact | percentage points |
| `empty_retrieval` | retrieval | is the search returning nothing more often? | Fisher exact | percentage points |
| `top_page_mix` | retrieval | is it leaning on different pages? | G-test | Jensen-Shannon bits |
| `top_score` | retrieval | have the match scores dropped? | KS + relative shift | relative change |
| `latency` | latency | is it slower? | KS on log-latency | p95 ratio |
| `model_mix` | traffic | did the deployment change under the traffic? | none (descriptive) | PSI |

Three rules keep it quiet:

- **A check has to be both significant and big enough to matter.** With enough requests a half-point difference is "significant". It is not worth waking anyone.
- **Nine checks at alpha 0.05 would false-alarm about one report in three**, so the p-values are corrected across checks with Benjamini-Hochberg at a false-discovery rate of 0.05.
- **A window with fewer than 30 events skips the check and says so.** A monitor that guesses from twelve requests is worse than one that admits it cannot tell.

Here is the drift side on two 400-request windows where half the later traffic moved to a topic the handbooks do not cover (`reports/drift-new-topic.md`):

```
$ python -m ragmon drift --log week.jsonl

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
```

Note the two `ok` rows with small p-values: latency moved by 2.6% and the page mix by 0.05 bits. Both are "significant" at n=400 and neither is worth an alert, which is exactly what the effect gate is for. `top_score` is skipped because that log never recorded a score.

## The demo data is real

`data/logs/baseline.jsonl` and `data/logs/current.jsonl` are built from the two run files in `data/runs/` by `scripts/make_demo_logs.py`. Every field is what the system actually returned in that run: the question, whether it answered, the pages it retrieved, the top score, and the measured latency. The only invented field is the timestamp, because a run file records no arrival times. `data/runs/` holds four runs of the same 40 questions, so the comparisons can be checked against the harness's own report.

## Does the monitor work?

`scripts/power_study.py` runs the checks over 100 synthetic streams per scenario, 2,000 requests each, built by `scripts/make_stream.py` from the same real question bank. A stream is one simulated week. The point is to measure the monitor, not the assistant:

| scenario | requests per stream | alert | watch | ok |
|---|---|---|---|---|
| nothing changed | 2000 | 0% | 4% | 96% |
| a 10-point refusal increase | 2000 | 0% | 20% | 80% |
| a 35-point refusal increase | 2000 | 100% | 0% | 0% |
| a 35-point refusal increase | 400 | 91% | 9% | 0% |
| half the traffic moves to a new topic | 2000 | 100% | 0% | 0% |

Two things to read from that table. It did not cry wolf once in 100 unchanged weeks, and it never missed the big regression. It also did not alert on a 10-point shift, by design: the alert line for a rate is 20 points, so a 10-point change shows up as a watch. If that is the wrong line for your system, `Thresholds` takes a different one.

The same study, per check, is in `reports/study.md`. The two real reports are in `reports/compare-real.md` and `reports/drift-real.md`.

## What a small evaluation set can and cannot say

```
$ python -m ragmon power --p1 0.6 --n 40

With 40 questions per run, at a baseline pass rate of 60%:
- smallest detectable change: **27%** (80% power, alpha 0.05)
- a real 5% change is caught 7% of the time
- a real 10% change is caught 15% of the time
- a real 15% change is caught 30% of the time
- a real 20% change is caught 50% of the time
- a real 30% change is caught 89% of the time
```

This is the number that stops a 5-point drop on 40 questions from becoming a rollback, or a story in a stand-up. The honest fix is more questions, not a smaller threshold.

## Using it on a real service

Log one line per request. Only `ts` and `query` are required; each extra field turns on another check.

```json
{"ts": "2026-12-22T10:14:03+05:30", "query": "how many marks for condonation", "answered": true,
 "retrieved": [["oakton", 31], ["gdgu", 12]], "top_score": 15.9, "latency_ms": 41.2, "model": "hybrid"}
```

```
python -m ragmon drift --baseline before.jsonl --current after.jsonl
python -m ragmon drift --log week.jsonl --split-at 2026-12-24T00:00:00+05:30
python -m ragmon compare --before run-a.json --after run-b.json --split test
```

Exit codes are `0` ok, `1` watch, `2` alert, so a deploy that makes the assistant worse fails a pipeline instead of being noticed by a student. Both commands write markdown and JSON next to the terminal output, and every number in the markdown is a field in the JSON.

## How it is built

```
ragmon/events.py    the log format, with every rejected line counted and explained
ragmon/stats.py     Wilson intervals, Fisher exact, McNemar, KS, G-test, PSI, JS, bootstrap, power, BH
ragmon/textfeat.py  hashed TF-IDF features, stable across processes (no salted hash())
ragmon/drift.py     the nine checks and the verdict
ragmon/quality.py   the pass rule for one evaluation question
ragmon/compare.py   the paired comparison of two runs
ragmon/report.py    markdown and JSON
ragmon/cli.py       drift, compare, power
```

111 tests, no runtime dependencies. `pytest` is the only development dependency.

## Limits

- **Drift is not a verdict.** A drift report says the two windows differ, and it fires on deployment changes too: the real demo pair changes retrieval mode, so latency and the model mix move as well. Whether the system got worse is what `compare` answers, and it needs a run of the evaluation set before and after.
- **The statistics are asymptotic in places.** The KS p-value uses the Kolmogorov limit with a small-sample correction and assumes a continuous distribution, which is why query length uses a histogram test instead. At 30 to 100 events per window, treat p-values near the line as approximate.
- **The pass rule is one definition.** End to end means "right answer, right page, or a correct refusal". It reproduces the eval harness's own end-to-end figure on all four runs in `data/runs/`, but a system that paraphrases correctly without the recorded answer key will be undercounted.
- **The synthetic streams are a model of traffic**, not traffic. They measure the monitor; they say nothing about the assistant.
- **The minimum detectable effect is an approximation.** It comes from the usual two-proportion power formula, which ignores the pairing. Paired results are more informative than that, so the printed figure is a ceiling on what the run can detect, not an exact threshold.
- **No automatic diagnosis.** It tells you a rate moved and which questions broke; finding the cause is still work.

## Licence

MIT. The four run files in `data/runs/` come from my own [RAG eval harness](https://github.com/Aashritha2005/rag-eval-harness) and are MIT too.
