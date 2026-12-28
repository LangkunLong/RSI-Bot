# Paired matched-entry-feedback research harness

This repository contains an offline, synthetic-only harness for testing the
information value of matched-entry feedback. It is not a new trading strategy,
a production transport integration, a deployment authorization, or evidence
of profitability. No data, account state, live receipt, authorization, secret,
or environment configuration is committed.

## Protocol

- Freeze the chronology, the causal prefixes, and the same initial account and
  policy for each pair. Use six settled decision states and three paired draws
  per state. The next window is not available to either decision maker.
- Arm A receives the matched-entry counterfactual sidecar. Arm B receives the
  same native packed request minus that sidecar and its explanation. Recompute
  the context identity after masking; the verifier reconstructs A from B and
  checks equality. Do not repack the shorter arm or expose assignment labels.
- A fixed **synthetic** seed balances pair order (nine AB and nine BA) with
  one or two AB pairs per state. Within each decision, allow two optional probes
  and a final commitment, or a permitted correction within the same three-call
  ceiling. Each pair starts independently; no carry across episodes.
- Verify all receipt-backed decisions and independently reproduce any cited
  probe admissions before opening the first next-window target. Score opaque
  decisions on the same starting account; compute the same comparisons for
  continuation, recency, persist, always-on and fixed P0.
- Primary score: the worse of the base and stress paired net-return
  differences, then mean over draws and equally weighted states. Require at
  least 0.10 percentage points, four positive states, a positive conditional
  bootstrap lower bound, and no average drawdown increase against the masked
  arm or continuation in either cost scenario. Conditional resampling of draws
  within six fixed states is not an independent market holdout.

## Run the offline checks

```sh
python -m pytest -q --no-cov tests/test_paired_feedback_ablation.py tests/test_paired_feedback_loop.py tests/test_paired_feedback_mock_transport.py
python -m scripts.verify
```

The primitives, decision loop and scoring functions are in
`scripts/paired_feedback_ablation.py` and `scripts/paired_feedback_loop.py`.
`scripts/paired_feedback_mock_transport.py` uses a module-owned stand-in for
native transport. The mock tests check exact request custody, journal replay,
unique intent/receipt identities, whole-campaign and per-episode limits,
unknown-dispatch handling, and refusal to substitute arbitrary transport
callbacks. Synthetic prices, cost reservations and metering are test values,
not a provider quote or spending authorization. The provider launch path is
deliberately disabled. An actual experiment requires separately authorized
input custody, authenticated execution identity, immutable approval and a
reviewed transport boundary; a synthetic green result never grants these.
