# Decision: two probes are a ceiling, not a quota

Let the researcher choose when to stop searching and commit. The objective is
continuous adaptation: keep, revise, or pause entries when the evidence
warrants it. A new strategy is not required. Do not change the existing
backtester, strategy space, cost scenarios, or eligibility checks for this test.

## Evidence and limits

The [2023–24 development replay](continuous-research-2023-24.md) used two
probe attempts before every commitment. All three adopted strategies came
from the first probe. One second probe was a duplicate; another supported
a prediction that its candidate would worsen the result relative to its parent,
and the researcher kept the incumbent. We did not record a decision before the
second probe, so we cannot know whether it changed the researcher's mind.
Two of three adoption forecasts predicted a decrease relative to the continuing
incumbent where the measured effect was an increase. Forecast accuracy and the
value of the strategy decision should be reported separately.

The approach is inspired by [value-of-computation research][metareasoning] and
[cost-aware stopping][stopping]. Ask what the next test could change, rather
than inventing an expected dollar value or assuming a larger search improves
trading. Stop early when further evidence is not useful. The sequence permits
another test if uncertainty remains, including after a successful first probe.

## Offline prototype and acceptance

- The separately hashed `plan_optional_replay` / `run_optional_replay` mode
  uses scripted workers with zero provider cost. It cannot use the paid route.
  The fixed two-probe replay is still the native runner's default; its
  behavior and historical artifacts are unchanged.
- At each decision, commit immediately or request a retrospective probe of
  one change from a measured parent. Before testing, state what the result
  could change. See each verified result before deciding again. Invalid and
  duplicate attempts spend slots without manufacturing a measurement.
- Allow zero, one, or two probes under the same worst-case ceiling: three
  calls including one commitment per decision. After two attempts only a
  commitment is valid. Only a cited eligible measured policy can be adopted.
  KEEP and ABSTAIN still differ: ABSTAIN disables new entries, not exits.
- Keep the comparison explicit. Probe effects compare the candidate with its
  measured parent in the settled window. A commitment forecast compares next
  window against continuing the same incumbent and entry permission, not
  fixed P0. Record both cost scenarios.
- After a window settles under an optional researcher decision, the next
  packet also compares entries enabled and disabled on that same settled
  window, holding the starting account, pending orders, exit rules, chosen
  policy and costs fixed. Both branches report return, window drawdown,
  exposure and fills for both cost scenarios. Only the factual branch carries
  into the next window. The alternative is not a forecast, a prescription to
  trade, or a new probe or model call. There is no comparison before the
  first decision, and the default fixed-two runner does not add this field.
- Synthetic checks exercise all three paths, verify the cap, reject stale or
  future citations and unmeasured adoption, reconstruct decisions after a
  restart without repeating calls, and check that later data cannot alter
  earlier requests. This verifies the controller, not model judgment or returns.

## Native historical replay (opt-in)

Use `--optional-probes` on both `python -m scripts.continuous_research_replay plan`
and its `run` command. `plan` is offline. Prepare fresh verified prefix
custody from the registered four-file development bundle on the exact
committed source, and use the same frozen researcher artifact. Do not edit or
reuse a registry made for another revision. Give each arm its own literal
journal path and a separately approved plan digest. The native optional plan
reserves the same maximum 21 dispatches (up to 2 probes plus 1 commitment
across 7 decisions) and $8.0941056 worst-case budget as fixed-two. That ceiling
is a software limit, **not** approval to spend. Provider preflight, receipts,
and fail-closed handling of uncertain attempts are the same as fixed-two.
The matched feedback uses the version-2 optional plan and requires fresh
approval; it does not rewrite version-1 journals. Synthetic and mock HTTP
checks validate the controller, not whether a model will act on the feedback.

If a later evaluation is separately approved, compare optional stopping with
the original fixed-two arm under the same maximum calls, costs, revealed
market history and strategy rules. Predefine how to compare decisions,
outcomes and research effort; report attempts, measured calls and cost. If
possible, record a provisional choice before the next test to distinguish
confirming evidence from a decision change. This integration does not record
a provisional choice, so it cannot isolate whether an individual probe changed
the final decision.
The prompts and matched entry feedback differ, so this compares the two
complete protocols, not optional stopping or matched feedback in isolation.
Fewer calls alone are not success. No new model calls, unseen-data tests,
forward deployment or collector changes are authorized here.

## Invalid commitment recovery (v3, opt-in)

Use both `--optional-probes` and `--recover-commitments` on `plan` and `run` for
a fresh, separately approved v3 replay. Fixed-two and the legacy v2 optional
mode keep their existing behavior. An old journal cannot adopt the new plan.

If a fully metered response matches the current context but its commitment
fails local validation, record the rejection. With a call slot left in that
decision's budget, ask once for a valid commitment with the same revealed
evidence and the validation reason. The researcher can choose any eligible
action; this is not another probe. The response reuses the existing validator
and counts toward the unchanged three-call boundary and 21-call replay limits.

If no slot remains or that correction is also semantically invalid, record
`NO_VALID_COMMITMENT` and carry the current policy and entry permission forward.
Positions, exits and pending orders remain in the actual account. This is not a
model choice or forecast; its outcome is not graded as one. Reports distinguish
first-pass decisions, corrected decisions and missing decisions. Wrong contexts,
unrecognized actions, uncertain dispatch, invalid receipts and input
integrity failures still block. No future observations enter a correction.

[metareasoning]: https://doi.org/10.1016/0004-3702(91)90015-C
[stopping]: https://proceedings.mlr.press/v306/xie26c.html
