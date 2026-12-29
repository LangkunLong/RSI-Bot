# Entry-origin feedback: matched retrospective comparison

Purpose: test whether supplemental neutral entry-origin reporting improves the frozen researcher's subsequent choices. This is a learning-system experiment, not manual tuning of a strategy. Both arms used the same exposed 2023–24 historical data (8 quarters, 502 sessions), continuous account carry, 90 legacy rules, optional 0–2 probes, fixed P0, $100,000 initial account and 10/25 bps per-side transaction costs. A retained existing matched-entry feedback; B added eight attribution fields. Order was A–B, B–A; model/protocol fixed except the additive field and dependent hashes. Fresh model draws were not locked to deterministic provider seeds.

## Stopped pilot and context repair

Initial A completed with seven KEEP decisions, returning +9.45%/+2.07%; B stopped before its fifth dispatch because the original 16 KiB guard would displace baseline evidence. Pilot: 11 settled calls, $0.0606193, no retries/unsettled; excluded from comparison. The experiment-only repair retained the 16,384-byte baseline packing, added a bounded 4,096-byte attribution extension under a 20 KiB envelope, and retained correction/reservation/digest guards. The exact failed state was reconstructed and separately verified, including positive and negative envelope controls. Legacy default unchanged. All 18 fresh B dispatches retained all eight fields and preserved original baseline evidence after supplemental field removal and normalization of dependent hashes.

## Fresh comparison

| Path | Base return | Stress return | Base max DD | Stress max DD | Calls | Model cost |
|---|---:|---:|---:|---:|---:|---:|
| 1A | +7.96% | +2.20% | 15.90% | 16.19% | 8 | $0.0414959 |
| 1B | -8.57% | -11.45% | 14.89% | 15.76% | 8 | $0.0538159 |
| 2B | -8.03% | -12.98% | 17.22% | 18.62% | 10 | $0.0536063 |
| 2A | +9.45% | +2.07% | 23.27% | 23.91% | 7 | $0.0383589 |
| Fixed P0 | +9.45% | +2.07% | 23.27% | 23.91% | 0 | $0 |
| Cash | 0% | 0% | 0% | 0% | 0 | $0 |

Fresh B−A differences in percentage points (base/stress): pair 1 return −16.525/−13.650, drawdown −1.005/−0.430; pair 2 return −17.484/−15.047, drawdown −6.048/−5.292. All four paths completed: 33 settled calls, $0.1872770; combined pilot and fresh $0.2478963, without pooling results. One 2B commitment and its permitted correction were invalid and triggered the existing carry rule. No unsettled calls, context overflows or replacement draws.

## Learning-system postmortem (separate from trading results)

A/B: 14/14 boundaries, 1/3 probes, 0/2 adoptions, 2/6 abstentions, 1/3 directionally supported forecasts, 0/1 rejected, 13/9 inconclusive and 0/1 ungraded carry. Only five action-changing forecasts received directional grades; improved calibration cannot be inferred. All 73 commitment evidence references resolved, but one B rationale inverted the interpretation of two negative signed CAGR effects after a rejected forecast. Correct citation does not ensure correct reasoning. Only one B rationale explicitly interpreted the additional counts, accurately. All four probes varied breakout lookback, not volume or exit. Both arms followed the preceding entry-permission winner 8/12 times; that winner persisted in only 9/24 available comparisons. No increase in mechanical signal chasing was demonstrated. The frozen researcher's common measured-risk/local-neighbor guidance and asymmetric eligibility for adoption versus retaining/abstaining deserve independent evaluation; causality is not established. No outer-loop researcher revision occurred.

### Trading endpoints

The B paths reduced drawdown but underperformed on both costs. B1 disabled new entries five times; its matched OFF alternative beat ON twice and lost three times. B2 abstained once and then carried forward; both OFF windows beat matched ON, but its Q2 2024 loss occurred while heavily invested. Differing strategy choices, exposure and account paths preclude additive attribution of final losses to abstention alone. Cash outperformed both B paths on return and drawdown in this retrospective window.

## Disposition

The preregistered return advancement gate failed. Do not adopt or activate the added model-facing feedback, change default policy, or alter cloud/runtime settings. Diagnostic attribution and the scoped envelope behavior are verified engineering findings; improvement in research judgment or trading returns is not. Two stochastic repeated paths on the same exposed market do not establish generalization or causal mechanism. The next research agenda evaluates the learning system independently of particular trading outcomes: evidence interpretation, future hypothesis testing, action-scoring symmetry, and comparison against a frozen researcher and strong causal controls. No new experimentation is authorized by this report.

Source snapshots and relevant test code are preserved as [inert research archive](../research/archive/2026-12-28-step1/README.md). Private data, request journals, actual model responses, sensitive identifiers and credentials are not included. Some supplemental scripts explicitly contain redactions and are not turnkey reproductions. Missing review scripts were not reconstructed.
