# Monitor behaviour

100 synthetic streams per row, split into two 50% windows. A stream is one simulated week of traffic. Alerts are counted per stream: a row at 100% caught every week, a row at 0% never cried wolf.

| scenario | requests per stream | alert | watch | ok |
|---|---|---|---|---|
| null | 2000 | 0% | 4% | 96% |
| regress 10pp | 2000 | 0% | 20% | 80% |
| regress 35pp | 2000 | 100% | 0% | 0% |
| regress 35pp, 200/window | 400 | 91% | 9% | 0% |
| new topic | 2000 | 100% | 0% | 0% |

## Which check fired

| check | null | regress 10pp | regress 35pp | regress 35pp, 200/window | new topic |
|---|---|---|---|---|---|
| `empty_retrieval` | 0% | 0% | 100% | 91% | 100% |
| `query_length` | 0% | 0% | 0% | 0% | 100% |
| `refusal_rate` | 0% | 0% | 100% | 91% | 100% |
| `top_page_mix` | 0% | 0% | 0% | 10% | 0% |
| `topic_mix` | 0% | 0% | 0% | 3% | 100% |
| `vocabulary_novelty` | 0% | 0% | 0% | 0% | 100% |

