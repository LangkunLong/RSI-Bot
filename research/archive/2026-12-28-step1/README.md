# Entry-origin feedback experiment archive

This archive preserves inert source from the completed, owner-reviewed retrospective Step 1 experiment. See [aggregate results and limitations](../../../docs/step1-entry-origin-feedback-2026-12-28.md). The original experiment source revision is `3ea83be696d6ca75c46e44421a94ae5d848d1ca1` (not the current archive-only revision). The baseline and both experiment versions are historical. No current runtime or configuration is changed by this archive.

- `observer/`: exact independently verified observer.
- `pilot/`: exact initial controller and patch; the first comparison stopped at its 16 KiB context guard and produced no complete pair.
- `fresh/`: exact final controller and agent transport; the experiment-specific bounded attribution extension preserves the original baseline packing and prevents displacement. The fresh comparison completed but failed its performance criterion.
- `tests/`: standalone synthetic observer tests and the exact integration test snapshot; `fixture-append.py.txt` is already incorporated in the full test file. Do not append it again.
- `supplement/`: retained repair-control, postmortem and launch snippets as redacted inert source; `README.md`, `ORIGINAL.sha256`, and `SHA256SUMS` explain exact versus redacted material. Some snippets intentionally contain placeholders and are not directly executable. Separate parity, interpretation and arithmetic review scripts were not retained.

For offline reconstruction, start from an isolated trusted checkout at the original public base. Copy the exact selected `.py.txt` source snapshots to their original paths and verify the archive manifest. Keep the pilot and fresh controller variants separate. Do not load data, private request journals or untrusted serialized objects; the historical dataset and exact model outputs are not included. Use offline synthetic fixtures and separately approved historical inputs only. The archive is not imported, linted, or executed by the default system and does not authorize paid inference. A new paid run requires its own approval and sealed plan. No old pilot resumption or replacement draws.
