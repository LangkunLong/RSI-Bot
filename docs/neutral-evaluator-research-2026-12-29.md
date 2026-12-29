# Independent learning-system evaluation — December 28, 2026

This retrospective development study evaluates the research process of the adaptive recurrent self-improving trading system, not the suitability of any trading strategy. The evaluator is an external assessor: compare the chosen action against continuation from the same account state, preserve signed effects under both cost scenarios, and measure forecast correctness separately from realized return and drawdown. A whole-path comparison against a frozen predecessor is required to evaluate researcher self-improvement; that comparison was not performed here.

## Historical reconstruction

Four previously completed historical paths were reconstructed without new model calls: 32/32 factual windows and 28/28 decision outcomes, all four runs completed successfully. Original source and corpus identity, semantic prefixes, factual portfolio/P0 outputs, conditional entry comparisons, and forecast effects were verified. The current Python/SQLite patch versions generated different storage bytes; a separately labeled diagnostic compared original outcome content by projecting only the two identified storage hash fields on verification copies. Raw recorded and reconstructed results remained unchanged. An independent two-window replay reproduced the pilot output byte-for-byte. **Strict original-byte receipt admission remains false.** These are retrospective reconstruction results on previously exposed data, not fresh market validation.

The neutral evaluator measured 54 newly normalized local comparisons (27 continuation and 27 conditional same-policy entry toggle). Of 28 outcomes, 27 were valid commitments: 22 unchanged decisions, five actual changes, one invalid carry excluded from grading. Of the five changes, three improved net return and two worsened it under both costs; all five reduced drawdown. Four of five directional forecasts were supported and one rejected; unchanged decisions remain inconclusive for directional forecasts. Conditional entry permission won in both costs in 16/27 comparisons and lost in 11/27; this is not evidence that a strategy adoption beat its incumbent. Signed local results cannot be summed into continuous portfolio returns. One rejected CAGR forecast had two negative measured effects that were subsequently interpreted as positive. This is a concrete evidence interpretation failure, separate from trading performance. The researcher methodology remained frozen throughout.

## Blinded evidence-comprehension comparison

Sixteen synthetic, matched cases compared original evidence (A) with identical raw evidence plus a deterministic signed comparison table (B). The table supplied factual values and identifiers, no forecast verdict or strategy recommendation; the model, route, output allowance and case order protocol were fixed. Grading used a presealed answer key and independent verification. All 32 requests settled, no retries, no transport failures or invalid outputs, total inference cost $0.0627484. The earlier rejected one-call attempt cost $0.0024749 and is excluded from these results.

| Required facts correct | A | B |
|---|---:|---:|
| All required fields | 9/16 | 8/16 |
| Arithmetic | 15/16 | 16/16 |
| Comparator identification | 13/16 | 11/16 |
| Interpretation | 10/16 | 12/16 |

Eight pairs were correct in both arms, seven incorrect in both, one correct only in A, and none correct only in B. Paired change: −6.25 percentage points. The factual table improved arithmetic and interpretation scores but introduced two comparator-scope attribution errors; one was the sole complete-case regression. No newly induced false-supported forecast was observed. The advancement criterion failed: **do not adopt the added table**. This small synthetic comparison tests comprehension, not general reasoning ability, trading performance or recurrent self-improvement.

## Next research step

Retain the original researcher-facing evidence and use independent measurement outside the model's decision process. Prepare an additive composable full-loop benchmark that preserves all 90 legacy choices, selectable exit lengths, original feedback, budgets and execution semantics; verify parity and synthetic opportunity/null controls offline before a separately authorized experiment. Researcher-authored methodological improvements require evaluation against a frozen predecessor on untouched tasks afterward. The additive full-loop benchmark is not integrated or qualified by these results. No default trading or research-runtime behavior changed.

The [archive](../research/archive/2026-12-29-neutral-evaluator/README.md) retains inert source/test snapshots and describes their validation and limits.
