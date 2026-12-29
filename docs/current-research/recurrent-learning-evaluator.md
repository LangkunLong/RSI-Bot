# Recurrent researcher integration and evaluation

## System integration

The historical research loop connects strategy experimentation, evidence-grounded feedback, researcher-authored method revisions, and independent evaluation. The opt-in offline research path attaches a deterministic learning assessment to each closed recurrent replay and a paired assessment to the matched comparison. The existing trading engine, strategy interface, and decision gate are unchanged.

The assessment uses the existing neutral signed comparator and the known-answer decision-value evaluator. It reports decision validity, evidence grounding, conditional same-opening alternatives and research resource use separately from portfolio returns and risk. KEEP and ABSTAIN remain legitimate decisions. Decision regret and information gain require complete evaluator-owned alternatives; incomplete market evidence is explicitly unidentifiable, not a zero or a failure score. No evaluator report is passed to the model during its decisions.

A narrow compatibility change removed three redundant constraints from the provider-facing revision response format while retaining full local validation. A previously rejected request subsequently produced a valid method proposal. This identifies a compatible request format, not a confirmed cause for each earlier rejection. Successful calls and earlier unresolved attempts are separately accounted for; unknown charges are not assumed to be zero.

## Completed paired synthetic experiment

The original researcher and its unedited self-authored revision completed the same chronological synthetic backtest under the same research allowance and cost assumptions.

| Metric | Original | Revised |
| --- | ---: | ---: |
| Settled model calls | 2 | 6 |
| Measured strategy probes | 0 | 4 |
| Valid KEEP decisions | 2 | 2 |
| Execution errors | 0 | 0 |
| After-cost return | -0.39933% | -0.39933% |
| Higher-cost return | -0.57720% | -0.57720% |
| Maximum drawdown | 2.47257% | 2.47257% |
| Higher-cost drawdown | 2.55616% | 2.55616% |

All four revised-researcher probes tested distinct policies with measured metrics identical to the incumbent; all four predicted improvements were rejected. The researcher recognized overlap and retained the incumbent. The additional search acquired local negative evidence but did not alter the decisions or portfolio outcomes. One probe rationale described a different adjustment from the actual structured action; this was a research-grounding discrepancy, not an execution error. It does not establish that extra probes are always wasteful or that the original was optimal.

Total settled inference cost was $0.0404481. The original preregistered acceptance gate classified the pair as incomparable because neither researcher changed its strategy. The original researcher was retained. This result demonstrates functioning research mechanics, not improved learning or trading profitability.

## Reproduction and scope

The privately retained study was independently audited and its exact backtest replay reproduced. This repository publishes aggregate results and reusable implementation with distinct public synthetic fixtures, not raw model journals, private operational metadata or sealed qualification cases. The public recurrent entry points require a scripted fixture and cannot launch a real provider call. Previously approved external runtime custody is not distributed. The code does not activate a strategy, deploy funds, collect forward data or change the existing live execution interface.

Run the actual public recurrent engine and evaluator through the deterministic fixture tests:

```bash
python -m pytest -q tests/test_fresh_native_author.py tests/test_fresh_learning_worlds.py tests/test_recurrent_learning_assessment.py
python -m scripts.verify
```

The private release candidate passed 676 tests and 34 subtests, with 12 private-archive-dependent skips. The public candidate uses independent synthetic regression controls; successful unit and synthetic tests establish implementation behavior, not market efficacy.

## Remaining research gap

Additional exploration should improve decision quality enough to justify its cost, including optimal stopping and abstention. Reuse the known-answer decision-value evaluator on independently sealed controls, reporting evidence accuracy, net decision regret and research cost separately from trading outcomes. Establish the next evaluation contract before new qualification cases; the completed comparison retains its original verdict.

Research foundations: [rational metareasoning](https://cocosci.princeton.edu/papers/callawayLearningToSelect.pdf), [decision-focused regret](https://proceedings.mlr.press/v337/yamao26a.html), and [agent reliability evaluation](https://proceedings.mlr.press/v306/rabanser26a.html).
