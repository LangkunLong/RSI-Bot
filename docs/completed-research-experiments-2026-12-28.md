# Completed RSI Bot research experiments — December 2026

These completed studies evaluate an adaptive, recurrent self-improving trading research system. Historical results use retrospective development data; synthetic results test specific capabilities rather than market profitability. Model-inference costs are separate from simulated trading costs.

## 1. Historical Kimi replays

Three continuous replays used the same 2023–24 historical prefixes, covering 502 evaluation sessions across eight quarters.

| Replay protocol | Base return | Stress return | Settled calls | Model cost |
| --- | ---: | ---: | ---: | ---: |
| Fixed two-probe replay | +23.49257% | +17.53155% | 21 | $0.1151534 |
| Optional 0–2 probes | −8.56787% | −11.45213% | 9 | $0.0527121 |
| Optional V3 with matched entry feedback | −14.73274% | −18.78048% | 9 | $0.0474711 |
| Fixed P0 benchmark | +9.44960% | +2.06978% | 0 | $0 |

The original positive result and its strategy decisions are documented in [Continuous research replay: 2023–24 development results](continuous-research-2023-24.md).

In the V3 replay, all six decisions with matched entry ON/OFF feedback selected the same entry permission as a simple rule that chose the better-performing permission from the previous quarter. The opposite permission performed better in the following quarter in three of those six comparisons. Two abstention quarters recorded five inherited-position sales each but no new buys.

These are different protocols, not a controlled one-variable comparison. The positive original result does not establish that feedback caused the performance difference, and the later negative results do not establish that optional probing or matched entry feedback caused the decline.

## 2. Matched feedback ablation

The full-feedback and feedback-masked arms were compared in 18 matched pairs across six historical decision states:

- 2023-06-30, 2023-09-29, 2023-12-29
- 2024-03-28, 2024-06-28, 2024-09-30

The run used 47 settled calls and cost **$0.2365745**.

| Outcome | Result |
| --- | --- |
| Robust paired return effect | −0.7085 percentage points |
| Positive state-level aggregates | 1/6 |
| Drawdown improvement, base / stress | Approximately 1.05 / 1.12 pp |
| Decisions changed by feedback | 6/18: three favorable, three adverse |

The return result failed the advancement gate. The observed drawdown improvement is a separate finding, not evidence of overall improvement.

## 3. Synthetic strategy-space discovery

The initial experiment received 576 syntactically valid JSON responses that were rejected by the response contract, resulting in 64 fallback decisions. It cost $3.4249282 and did not provide usable evidence about strategy discovery.

After correcting the response contract, the development comparison and a fresh synthetic confirmation completed with no protocol failures or fallbacks.

| Test | Tasks / commitments | Settled calls | Model cost |
| --- | ---: | ---: | ---: |
| Corrected development comparison | 32 / 128 | 240 | $1.7138031 |
| Fresh synthetic confirmation | 32 / 128 | 230 | $1.6293236 |

The primary comparison measured robust paired gains from the expanded strategy space versus the legacy space on eight composition tasks, where opportunities required rules outside the original parameter grid.

| Outcome | Development | Fresh confirmation |
| --- | ---: | ---: |
| Kimi paired gain | +0.820884 pp | +0.574638 pp |
| Kimi positive / tied outcomes | 4/8 / 4/8 | 3/8 / 5/8 |
| Systematic-search paired gain | +1.017024 pp | +1.102581 pp |
| Systematic-search opportunities filled | 7/8 | 8/8 |
| Systematic-search positive outcomes | 5/8 | 6/8 |
| Kimi excess drawdown, base / stress | 0.017872 / 0.018785 pp | 0.003121 / 0.003912 pp |

Kimi demonstrated some ability to discover planted opportunities outside the original grid, but systematic search performed better. Both Kimi comparisons failed the predeclared strict drawdown gate. Neither result qualified the expanded search space for adoption.

## 4. Research-reasoning pilot

Four synthetic development cases compared the original researcher (A), a manually revised reasoning prompt (B), and systematic search (C).

The experiment used 12 commitments, 29 calls, and cost $0.2071024.

| Arm | Base result | Stress result |
| --- | ---: | ---: |
| Original researcher A | +1.303866% | +1.271990% |
| Revised researcher B | +0.966313% | +0.942423% |
| Systematic search C | +1.002623% | +0.978679% |

The worst paired cost differences were −0.337553 pp for B versus A and −0.043930 pp for B versus C. A discovered a composable trade that B abstained from. A had three supported forecasts out of five, versus one out of ten for B.

The revised reasoning prompt was not advanced. Four development cases do not constitute independent qualification.

## 5. Researcher self-revision

One M1-style reflection call cost $0.0112704. The proposed researcher revision incorrectly characterized measured evidence, misplaced evidence references, and made an unsupported feasibility claim.

The validation gate rejected it and retained the original researcher. This was not a GEPA optimization campaign and demonstrated no researcher improvement.

## 6. Deterministic continuous strategy-selection replay

A separate offline experiment compared two deterministic strategy-selection configurations over eight quarters and 502 sessions in 2023–24. S0 offered eight legacy candidates per decision. S1 replaced four of those eight offers with composable expressions, rather than adding expressions to the legacy space.

Both arms carried their portfolios continuously through seven decisions each, with 112 charged offers in total and zero model calls. Base and stress transaction costs were 10 and 25 basis points per side.

| Path | Base return | Stress return | Base drawdown | Stress drawdown |
| --- | ---: | ---: | ---: | ---: |
| Cash | 0.00% | 0.00% | 0.00% | 0.00% |
| Fixed P0 | +9.4496% | +2.0698% | 23.2668% | 23.9072% |
| Legacy S0 | −6.0986% | −12.4537% | 23.0646% | 25.5728% |
| Composable S1 | −29.6861% | −34.2587% | 37.8408% | 40.5127% |

The worst paired S1−S0 difference was −23.58745 pp under base costs; the separate stress difference was −21.80496 pp. Approximately 55% of the return gap arose in the third and fourth quarters of 2023. S1 incurred less recorded trading friction than S0, so fees alone cannot explain its worse performance.

### Independent postmortem

- Three of five S1 strategy changes reversed their previous advantage relative to matched P0 in the following quarter. Only one retained positive eligible utility.
- One E3 expression recorded no fresh buys but five inherited-position closures in its historical evaluation. That met the existing activity requirement despite no new entry activity. The next quarter again recorded no buys and five inherited-position sales. The following quarter had no trading.
- Counting inherited exits as evidence of new-entry performance is a weakness in the designed eligibility and attribution criteria, not an established execution-engine defect.

This experiment tested a specific candidate-offer and deterministic selection procedure, not Kimi. Because some legacy offers were replaced and exit lookback was fixed at ten sessions, it cannot establish that composable strategies are inherently worse. No strategy was advanced from this experiment.

## Conclusion

The research loop has demonstrated operational adaptation and some synthetic strategy-discovery capability. However, the completed comparisons do not establish a reliable improvement in market returns from additional feedback, expanded strategy representation, revised reasoning instructions, or researcher self-revision.

**None of these results independently establishes a reliable market edge or qualifies a new strategy or researcher for adoption.** Independent market validation remains necessary.
