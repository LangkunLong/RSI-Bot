"""Offline matched-feedback primitives for controlled synthetic research."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from typing import Any


from core import price_volume_agents as m1
from core.price_volume_research import PolicyActivation, PolicySpec, research_utility
from core.selection import continuous as c

SCENARIOS = ("base", "stress")
CLAUSE = (
    " Matched entry feedback replays this settled window from the same starting account and policy, "
    "preserving pending orders and exits; only new entry permission changes. Returns and window "
    "drawdown are fractions. The alternative is retrospective, not portfolio history or a forecast."
)
_MISSING = object()


class Blocked(ValueError):
    """Unavailable or mismatched custody is not permissible experimental evidence."""


def require(ok: bool, reason: str) -> None:
    if not ok:
        raise Blocked(reason)


def envelope_hashes(request: dict[str, Any]) -> tuple[str, str]:
    ctx = m1._context(request)
    require(ctx == request, "packet context hash mismatch")
    return ctx["context_sha256"], m1.content_hash(ctx)


def paired_packets(
    full: dict[str, Any], agent: dict[str, Any], *, expected_context: str, expected_request: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Post-packing redaction: never re-enter the history truncator for the mask arm."""
    require(envelope_hashes(full) == (expected_context, expected_request), "wrong historical packet identity")
    require(full["phase"] == m1.CONTINUOUS_NATIVE_OPTIONAL_PHASE and full["probe_slot"] == 1
            and full["remaining_probe_attempts"] == 2 and not full["probes"], "not an eligible first decision")
    require(full["settled_account"]["end"] and full["diagnostic_scope"].count(CLAUSE) == 1,
            "unrecognized matched-entry explanation")
    masked = deepcopy(full)
    feedback = masked["settled_account"].pop("matched_entry_feedback", _MISSING)
    require(feedback is not _MISSING and isinstance(feedback, dict), "matched-entry evidence missing")
    masked["diagnostic_scope"] = masked["diagnostic_scope"].replace(CLAUSE, "", 1)
    masked = m1._context(masked)
    verify_pair(full, masked, agent, feedback)
    return deepcopy(full), masked


def verify_pair(full: dict, masked: dict, agent: dict, feedback: dict | None = None) -> None:
    """Prove exact equality after reinserting only the treatment and recomputing identity."""
    for request in (full, masked):
        envelope_hashes(request)
        require(len(m1.canonical_json_bytes({"agent": agent, "request": request})) <= m1.MAX_REQUEST_BYTES,
                "packet exceeds frozen byte cap")
        correction = c._correction_request(request, f"window:{request['turn']}:decision:1",
                                           "x" * c._CORRECTION_REASON_CHARS)
        require(len(m1.canonical_json_bytes({"agent": agent, "request": correction})) <= m1.MAX_REQUEST_BYTES,
                "packet exceeds correction reserve")
    require("matched_entry_feedback" not in masked["settled_account"], "mask still contains feedback")
    require(masked["diagnostic_scope"] == full["diagnostic_scope"].replace(CLAUSE, "", 1),
            "mask changed other scope")
    restored = deepcopy(masked)
    restored["settled_account"]["matched_entry_feedback"] = (
        deepcopy(full["settled_account"]["matched_entry_feedback"]) if feedback is None else deepcopy(feedback)
    )
    restored["diagnostic_scope"] = full["diagnostic_scope"]
    require(m1.canonical_json_bytes(m1._context(restored)) == m1.canonical_json_bytes(full),
            "a non-treatment field changed")


def choose_recency(request: dict[str, Any]) -> bool:
    sidecar = request["settled_account"].get("matched_entry_feedback")
    if sidecar is None:
        return request["incumbent_entries_enabled"]
    diffs = [
        sidecar["entries_on"][s]["total_return"] - sidecar["entries_off"][s]["total_return"]
        for s in SCENARIOS
    ]
    if min(diffs) > 0:
        return True
    if max(diffs) < 0:
        return False
    return request["incumbent_entries_enabled"]


def choose_persist(request: dict[str, Any]) -> bool:
    return request["incumbent_entries_enabled"]


def recorded_action(decision: dict, incumbent: PolicySpec) -> tuple[PolicySpec, bool]:
    """Interpret the verified compact receipt, whose ABSTAIN wire hash is null."""
    action = decision["action"]
    enabled = decision["new_entries_enabled_next_window"]
    policy = PolicySpec(**decision["policy"])
    require(action in {"KEEP", "ABSTAIN", "ADOPT"} and type(enabled) is bool
            and enabled == (action != "ABSTAIN"), "historical entry permission does not match commitment")
    require(policy.entry_rule == incumbent.entry_rule, "historical policy leaves the frozen grammar")
    if action == "ABSTAIN":
        require(decision["policy_hash"] is None and policy == incumbent,
                "ABSTAIN must retain the prior incumbent with a null policy hash")
    else:
        require(m1.policy_hash(policy) == decision["policy_hash"]
                and (action == "ADOPT") == (policy != incumbent), "historical action or policy hash does not match")
    return policy, enabled


def retained_schedule(decisions: list[dict], warm_start: str, boundary: int) -> tuple[PolicyActivation, ...]:
    schedule = [PolicyActivation(warm_start, c.P0)]
    for expected, decision in enumerate(decisions[:boundary]):
        require(decision["window"] == expected, "invalid historical commitment sequence")
        policy, enabled = recorded_action(decision, schedule[-1].policy)
        schedule.append(PolicyActivation(decision["activation_date"], policy, allow_entries=enabled))
    return tuple(schedule)


def measure_settled(data: dict, predecessor_data: dict, schedule: tuple[PolicyActivation, ...], windows: tuple[c.Window, ...],
                    warmup: tuple[str, ...], index: int) -> dict:
    """Historical treatment boundary; no next-window data is accepted or returned."""
    w = windows[index]
    c._prefix(data, warmup + tuple(day for prior in windows[:index + 1] for day in prior.sessions),
              windows[:index + 1])
    start, end = windows[0].sessions[0], w.sessions[-1]
    require(schedule[-1].session == w.sessions[0], "factual activation does not match settled window")
    factual = c._evaluate(data, schedule, start, end, True)
    p0 = c._evaluate(data, schedule[:1], start, end, True)
    require(c._complete(factual) and c._complete(p0), "incomplete factual/P0 evaluation")
    previous_window = windows[index - 1]
    c._prefix(predecessor_data, warmup + tuple(day for prior in windows[:index] for day in prior.sessions),
              windows[:index])
    previous = c._evaluate(predecessor_data, schedule[:-1], start, previous_window.sessions[-1], True)
    require(c._complete(previous), "incomplete predecessor evaluation")
    alternate_schedule = (*schedule[:-1], PolicyActivation(
        schedule[-1].session, schedule[-1].policy, allow_entries=not schedule[-1].allow_entries,
    ))
    alt = c._evaluate(data, alternate_schedule, start, end, True)
    for result in (factual, alt):
        c._check_carry(previous, result, windows[index - 1].sessions[-1], w.sessions[0])
    require(c._complete(alt), "incomplete matched alternative")
    portfolio = c._window_metrics(factual, w)
    feedback = c._entry_feedback(schedule[-1], portfolio, c._window_metrics(alt, w))
    return {
        "factual": factual,
        "p0": p0,
        "portfolio": portfolio,
        "fixed_p0": c._window_metrics(p0, w),
        "matched_entry_feedback": feedback,
    }


@dataclass(frozen=True)
class AdmittedProbe:
    policy_hash: str
    prefix_sha256: str
    factual_sha256: str
    evidence_id: str


def admit_measured_probe(
    data: dict, schedule: tuple[PolicyActivation, ...], windows: tuple[c.Window, ...], warmup: tuple[str, ...],
    index: int, state: dict, probe: dict, cited: list[str],
) -> AdmittedProbe:
    """Re-measure the historical one-field probe on its exact causal window."""
    w = windows[index]
    c._prefix(data, warmup + tuple(day for prior in windows[:index + 1] for day in prior.sessions),
              windows[:index + 1])
    incumbent = schedule[-1].policy
    candidate = PolicySpec(**probe["policy"])
    policy_hash = m1.policy_hash(candidate)
    evidence_id = probe["evidence_id"]
    changed = [name for name in m1.STRATEGY_GRAMMAR if getattr(candidate, name) != getattr(incumbent, name)]
    require(probe["status"] == "measured" and probe["eligible"] is True
            and evidence_id in cited and evidence_id in {f"window:{index}:probe:1", f"window:{index}:probe:2"}
            and probe["policy_hash"] == policy_hash and probe["parent_policy_hash"] == m1.policy_hash(incumbent)
            and candidate.entry_rule == incumbent.entry_rule and len(changed) == 1
            and getattr(candidate, changed[0]) in m1.STRATEGY_GRAMMAR[changed[0]]
            and probe["change"] == {"field": changed[0], "from": getattr(incumbent, changed[0]),
                                    "to": getattr(candidate, changed[0])},
            "ADOPT without a cited, eligible measured change from the frozen parent")
    start, end = windows[0].sessions[0], w.sessions[-1]
    measured = c._probe_metrics(data, schedule, w, start, end, True, candidate)
    require(research_utility(state["fixed_p0"], measured)["reason"] == "eligible",
            "ADOPT did not reproduce frozen activity/drawdown admission")
    return AdmittedProbe(policy_hash, w.prefix_sha256, m1.content_hash(state["factual"]), evidence_id)


def assess_blinded(
    data: dict, schedule: tuple[PolicyActivation, ...], windows: tuple[c.Window, ...], warmup: tuple[str, ...],
    index: int, factual: dict, actions: dict[str, tuple[PolicySpec, bool]], *, terminal: bool = False,
    admissions: dict[str, AdmittedProbe] | None = None,
) -> dict:
    """Receives only opaque action IDs plus policies/permissions, never packets or arm labels."""
    target = windows[index + 1]
    c._prefix(data, warmup + tuple(day for prior in windows[:index + 2] for day in prior.sessions),
              windows[:index + 2])
    start, end = windows[0].sessions[0], target.sessions[-1]
    opening = target.sessions[0]

    def evaluate(active):
        output = c._evaluate(data, active, start, end, not terminal)
        require(c._complete(output), "incomplete outcome; retain explicit invalid denominator")
        c._check_carry(factual, output, windows[index].sessions[-1], opening)
        return c._window_metrics(output, target), m1.content_hash(output)

    continuation, continuation_sha256 = evaluate(schedule)
    current = schedule[-1]
    out = {}
    for label, (policy, enabled) in actions.items():
        require(type(enabled) is bool, "entry permission must be boolean")
        require(isinstance(policy, PolicySpec) and policy.entry_rule == c.P0.entry_rule
                and all(getattr(policy, key) in values for key, values in m1.STRATEGY_GRAMMAR.items()),
                "decision is outside the frozen strategy grammar")
        if policy != current.policy:
            admission = (admissions or {}).get(label)
            require(enabled and isinstance(admission, AdmittedProbe)
                    and admission.policy_hash == m1.policy_hash(policy)
                    and admission.prefix_sha256 == windows[index].prefix_sha256
                    and admission.factual_sha256 == m1.content_hash(factual),
                    "changed policy lacks a valid same-state admitted probe")
        unchanged = policy == current.policy and enabled == current.allow_entries
        measured, outcome_sha256 = (continuation, continuation_sha256) if unchanged else evaluate(
            (*schedule, PolicyActivation(
                opening, policy, allow_entries=enabled,
            )),
        )
        signed = {
            s: {
                key: measured[s]["metrics"][key] - continuation[s]["metrics"][key]
                for key in ("total_return", "cagr", "max_drawdown", "closed_trade_count")
            }
            for s in SCENARIOS
        }
        out[label] = {
            "unchanged": unchanged, "next_window": measured, "account_sha256": outcome_sha256,
            "vs_continue_incumbent": signed,
            "worst_cost_return_lift": min(signed[s]["total_return"] for s in SCENARIOS),
            "no_drawdown_increase_either_cost": all(signed[s]["max_drawdown"] <= 1e-12 for s in SCENARIOS),
            "research_utility_vs_incumbent": research_utility(continuation, measured),
        }
    return out


def paired_effect(full: dict, masked: dict) -> dict:
    """Contrast full and masked within scenario, then take the worse cost."""
    effects = {
        scenario: {
            key: full["next_window"][scenario]["metrics"][key] - masked["next_window"][scenario]["metrics"][key]
            for key in ("total_return", "max_drawdown")
        }
        for scenario in SCENARIOS
    }
    return {
        "scenario_effects": effects,
        "worst_cost_paired_return_lift": min(row["total_return"] for row in effects.values()),
        "no_paired_drawdown_increase_either_cost": all(row["max_drawdown"] <= 1e-12 for row in effects.values()),
    }


def verify_outcome_identity(actual: dict, p0: dict, target_receipt: dict) -> None:
    require(c._complete(actual) and c._complete(p0)
            and m1.content_hash(actual) == target_receipt["account_sha256"]
            and m1.content_hash(p0) == target_receipt["p0_sha256"],
            "actual or fixed-P0 next-window replay does not match its permanent receipt")


def grade_prediction(assessment: dict, prediction: dict | None) -> dict:
    """Grade separately after the blind account result and action ledger are frozen."""
    if assessment.get("unchanged") or prediction is None:
        return {"verdict": "inconclusive", "signed_effects": {},
                "reason": "unchanged_action" if assessment.get("unchanged") else "missing_forecast"}
    return m1._hypothesis_outcome({"response": {"prediction": prediction}},
                                  assessment["research_utility_vs_incumbent"])
