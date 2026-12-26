# Continuous research replay: 2023–24 development results

The adaptive price-and-volume policy ended at **$123,492.57 (+23.49%)** versus
**$109,449.60 (+9.45%)** for fixed P0 under base simulation costs. It had a lower
maximum drawdown in both cost scenarios, but only one of its three adoption
forecasts was supported. This is a retrospective development result, not evidence
that feedback caused the performance difference.

## What ran

Each policy and cost scenario started with $100,000 and carried cash, positions,
and pending orders through 502 trading sessions across eight settled quarters,
with no resets. Another 756 earlier sessions were used for warmup. The frozen M1
researcher started from P0, saw only the released historical prefix and prior
settled feedback, and made each choice before the next quarter was revealed.
There was no GEPA retuning or human steering of the choices, and every selected
policy stayed in the same price-and-volume breakout family.

Seven choices settled: three ADOPT and four KEEP. Of 14 probes, 13 were measured
and one was a duplicate. The completed run settled 21 Kimi calls with no new
ambiguous calls, totaling 99,227 tokens and $0.1151534 in metered model cost.
Probe results are not portfolio returns.

## Portfolio results

| Metric | Base adaptive | Base P0 | Stress adaptive | Stress P0 |
| --- | ---: | ---: | ---: | ---: |
| Ending equity | $123,492.57 | $109,449.60 | $117,531.55 | $102,069.78 |
| Total return | +23.49% | +9.45% | +17.53% | +2.07% |
| Maximum drawdown | 13.58% | 23.27% | 14.44% | 23.91% |
| Closed trades | 83 | 116 | — | — |
| Turnover vs. starting equity | 34.35× | 47.45× | 33.43× | 45.76× |
| Simulated trading friction | $3,434.52 | $4,745.25 | $8,356.88 | $11,438.70 |
| Mean exposure at close | 93.26% | 93.31% | — | — |

Stress trade counts and exposure are not shown. Model cost is tracked
separately from simulated trading friction.

| Quarter | Decision | Breakout sessions | Exit sessions | Volume multiplier |
| --- | --- | ---: | ---: | ---: |
| 2023 Q1 | Start with P0 | 20 | 10 | 1.5× |
| 2023 Q2 | KEEP | 20 | 10 | 1.5× |
| 2023 Q3 | ADOPT | 20 | 10 | 2.0× |
| 2023 Q4 | KEEP | 20 | 10 | 2.0× |
| 2024 Q1 | ADOPT | 20 | 20 | 2.0× |
| 2024 Q2 | KEEP | 20 | 20 | 2.0× |
| 2024 Q3 | KEEP | 20 | 20 | 2.0× |
| 2024 Q4 | ADOPT | 20 | 20 | 1.5× |

Under base costs, the largest quarterly return gap was 2024 Q1: **+18.36%**
adaptive versus **+3.44%** P0. In 2024 Q4, adaptive returned **−0.12%** versus
**+5.52%** P0, even though the final adoption outperformed continuing the
previous adaptive policy in its separate comparison.

Of the three adoption forecasts, one was supported and two were rejected:
in each rejection, a predicted decrease was an increase. The four KEEP
decisions were inconclusive for directional scoring.

## Limits and source

The fixed P0 comparison does not isolate the effect of feedback from the
effect of changing policy. It does not substitute for the matched feedback and
search controls proposed in [#204](https://github.com/LangkunLong/RSI-Bot/issues/204).
This run does not establish performance on unseen data, in paper trading or
with live orders. Unseen-data testing is on hold, and this replay did not
change the separate prospective study [#189](https://github.com/LangkunLong/RSI-Bot/issues/189).

Source revision: [`96e0d6f`](https://github.com/LangkunLong/RSI-Bot/tree/96e0d6f8c0270fbbb51b4d652c682dbc25cbc63a).
See the continuous runner scope [#203](https://github.com/LangkunLong/RSI-Bot/issues/203)
and implementation [#206](https://github.com/LangkunLong/RSI-Bot/pull/206),
[#207](https://github.com/LangkunLong/RSI-Bot/pull/207),
[#209](https://github.com/LangkunLong/RSI-Bot/pull/209) and
[#211](https://github.com/LangkunLong/RSI-Bot/pull/211).
The development inputs and run artifacts are not included in the repository.
