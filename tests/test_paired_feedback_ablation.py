"""Synthetic acceptance checks; no provider, historical market input, or experiment dispatch."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import pytest

from core import price_volume_agents as m1
from core.price_volume_research import PolicyActivation, PolicySpec, research_prefix_digest
from core.selection import continuous as c
from scripts.paired_feedback_ablation import (
    Blocked,
    admit_measured_probe,
    assess_blinded,
    choose_persist,
    choose_recency,
    envelope_hashes,
    grade_prediction,
    measure_settled,
    paired_effect,
    paired_packets,
    recorded_action,
    retained_schedule,
    verify_outcome_identity,
    verify_pair,
)
from tests.conftest import price_volume_market_factory


def causal_prefix(market, end):
    return {
        **market,
        "bars": market["bars"].loc[market["bars"]["date"] <= end].copy(),
        "membership": market["membership"].loc[market["membership"]["effective_date"] <= end].copy(),
        "sessions": tuple(day for day in market["sessions"] if day <= end),
        "metadata": {**market["metadata"], "data_cutoff": end},
    }


class FixtureTape:
    approval = None

    def __init__(self):
        self.requests = {}
        self.records = []
        self.dispatches = 0

    def dispatch(self, call_id, request, agent, worker, limit, scratch):
        assert worker is False
        assert self.dispatches < limit
        assert call_id not in self.requests
        self.dispatches += 1
        self.requests[call_id] = deepcopy(request)
        enabled = request["incumbent_entries_enabled"]
        evidence = [request["settled_account"]["evidence_id"]]
        sequential = request["sequential_feedback"]
        if sequential and sequential["evidence_id"] not in evidence:
            evidence.append(sequential["evidence_id"])
        return {"status": "complete", "response": {
            "context_sha256": request["context_sha256"],
            "decision": {"action": "KEEP" if enabled else "ABSTAIN",
                         "policy_hash": request["incumbent_policy_hash"] if enabled else None},
            "evidence_ids": evidence,
            "prediction": {"metric": "cagr", "direction": "increase", "minimum_effect": 0,
                           "prior_verdict": sequential["hypothesis_outcome"]["verdict"] if sequential else None,
                           "rationale": "Synthetic scripted null preserves both incumbent and entry permission."},
        }}

    def record(self, kind, payload):
        self.records.append((kind, deepcopy(payload)))

    def next_kind(self):
        return None


def _market():
    return price_volume_market_factory.__wrapped__()(
        sessions=251, tickers=("AAA", "BBB", "CCC"),
        close_overrides={
            ("AAA", 192): 15, ("AAA", 199): 22, ("BBB", 200): 43, ("AAA", 201): 18,
            ("CCC", 205): 43, ("CCC", 206): 41, ("AAA", 206): 23,
            ("AAA", 207): 24, ("AAA", 209): 25, ("BBB", 211): 50, ("BBB", 213): 33,
            ("CCC", 217): 47, ("BBB", 223): 55, ("AAA", 233): 36, ("CCC", 238): 62,
        },
        volume_overrides={(ticker, i): 1800 for ticker, i in (
            ("AAA", 199), ("BBB", 200), ("CCC", 205), ("AAA", 206), ("AAA", 207),
            ("AAA", 209), ("BBB", 211), ("CCC", 217), ("BBB", 223), ("AAA", 233), ("CCC", 238),
        )},
    )


@pytest.fixture(scope="module")
def synthetic():
    market = _market()
    days = market["sessions"]
    windows = tuple(
        c.Window(days[i:i + 6], research_prefix_digest(causal_prefix(market, days[i + 5]), days[i + 5]))
        for i in range(200, 248, 6)
    )
    warmup = days[:200]
    tape = FixtureTape()
    result = c._run(tape, {"mode": c.NATIVE_RECOVERY_MODE, "plan_sha256": "a" * 64, "max_dispatches": 21},
                    windows, warmup, m1.BASELINE_AGENT, lambda day: causal_prefix(market, day), False, Path("."))
    assert result["status"] == "complete" and tape.dispatches == 7
    return market, warmup, windows, tape, result


@pytest.mark.parametrize("index", range(1, 7))
def test_six_actual_synthetic_packets_and_blinded_engine_outcomes(synthetic, index):
    market, warmup, windows, tape, result = synthetic
    original = tape.requests[f"window:{index}:decision:1"]
    full, masked = paired_packets(original, m1.BASELINE_AGENT, expected_context=original["context_sha256"],
                                  expected_request=m1.content_hash(original))
    assert "matched_entry_feedback" in full["settled_account"]
    assert "matched_entry_feedback" not in masked["settled_account"]
    assert full["prior_decisions"] == masked["prior_decisions"]
    assert full["sequential_feedback"] == masked["sequential_feedback"]
    assert full["remaining_probe_attempts"] == masked["remaining_probe_attempts"] == 2
    assert choose_persist(full) is choose_persist(masked)
    assert choose_recency(masked) is choose_persist(full)
    assert result["settlements"][index]["input_prefix_sha256"] == windows[index].prefix_sha256
    schedule = (
        PolicyActivation(windows[0].sessions[0], c.P0),
        *(PolicyActivation(w.sessions[0], c.P0) for w in windows[1:index + 1]),
    )
    predecessor = causal_prefix(market, windows[index - 1].sessions[-1])
    state = measure_settled(causal_prefix(market, windows[index].sessions[-1]), predecessor,
                            schedule, windows, warmup, index)
    assert m1.content_hash(state["factual"]) == result["settlements"][index]["account_sha256"]
    assert m1.content_hash(state["p0"]) == result["settlements"][index]["p0_sha256"]
    assert state["matched_entry_feedback"] == full["settled_account"]["matched_entry_feedback"]
    grades = assess_blinded(causal_prefix(market, windows[index + 1].sessions[-1]), schedule, windows, warmup,
                            index, state["factual"], {
                                "A01": (c.P0, choose_recency(full)), "A02": (c.P0, choose_persist(full)),
                                "A03": (c.P0, True), "A04": (c.P0, False),
                            }, terminal=index == 6)
    assert grades["A02"] == grades["A03"]
    assert grades["A02"]["unchanged"] is True
    assert all(g["total_return"] == 0 for g in grades["A02"]["vs_continue_incumbent"].values())
    assert set(grades["A04"]["next_window"]) == {"base", "stress"}
    assert grades["A04"]["unchanged"] is False
    prediction = {"metric": "cagr", "direction": "increase", "minimum_effect": 0.01}
    assert grade_prediction(grades["A02"], prediction)["reason"] == "unchanged_action"
    assert grade_prediction(grades["A04"], None)["reason"] == "missing_forecast"
    assert grade_prediction(grades["A04"], prediction)["verdict"] in {"supported", "rejected"}


def test_feedback_sensitive_positive_and_blind_null(synthetic):
    _, _, _, tape, _ = synthetic
    full = deepcopy(tape.requests["window:1:decision:1"])
    # Inject an explicitly synthetic feedback-only sensitivity target, not a historical observation.
    for name in ("base", "stress"):
        full["settled_account"]["matched_entry_feedback"]["entries_on"][name]["total_return"] = -0.10
        full["settled_account"]["matched_entry_feedback"]["entries_off"][name]["total_return"] = 0.02
    full = m1._context(full)
    context_hash, request_hash = envelope_hashes(full)
    full, masked = paired_packets(full, m1.BASELINE_AGENT, expected_context=context_hash,
                                  expected_request=request_hash)
    assert choose_recency(full) is False and choose_recency(masked) is True
    assert choose_persist(full) is True and choose_persist(masked) is True


def test_future_mutation_and_stale_prefix_are_not_admitted(synthetic):
    market, warmup, windows, tape, _ = synthetic
    index = 1
    end = windows[index].sessions[-1]
    changed = {**market, "bars": market["bars"].copy()}
    changed["bars"].loc[changed["bars"]["date"] > end, ["open", "high", "low", "close"]] *= 3
    schedule = tuple(PolicyActivation(w.sessions[0], c.P0) for w in windows[:index + 1])
    predecessor = causal_prefix(market, windows[index - 1].sessions[-1])
    factual = measure_settled(causal_prefix(market, end), predecessor, schedule, windows, warmup, index)
    immutable = measure_settled(causal_prefix(changed, end), predecessor, schedule, windows, warmup, index)
    assert factual == immutable
    # Run the trusted controller through settlement at the target boundary with both past-only reveals.
    for panel in (market, changed):
        local = FixtureTape()
        c._run(local, {"mode": c.NATIVE_RECOVERY_MODE, "plan_sha256": "a" * 64, "max_dispatches": 21},
               windows[:index + 1] + (windows[index + 1] if panel is market else c.Window(
                   windows[index + 1].sessions,
                   research_prefix_digest(causal_prefix(changed, windows[index + 1].sessions[-1]),
                                          windows[index + 1].sessions[-1]),
               ),), warmup, m1.BASELINE_AGENT, lambda day, panel=panel: causal_prefix(panel, day), False, Path("."))
        assert envelope_hashes(local.requests["window:1:decision:1"]) == envelope_hashes(
            tape.requests["window:1:decision:1"]
        )
    with pytest.raises(m1.CampaignBlocked, match="chronology"):
        measure_settled(changed, predecessor, schedule, windows, warmup, index)
    after_start = causal_prefix(changed, windows[index + 1].sessions[-1])
    with pytest.raises(m1.CampaignBlocked, match="changed"):
        assess_blinded(after_start, schedule, windows, warmup, index, factual["factual"], {"A02": (c.P0, True)})


def test_non_treatment_drift_stale_hash_wrong_slot_fail(synthetic):
    _, _, _, tape, _ = synthetic
    full = tape.requests["window:1:decision:1"]
    with pytest.raises(Blocked, match="wrong historical packet"):
        paired_packets(full, m1.BASELINE_AGENT, expected_context=full["context_sha256"],
                       expected_request="0" * 64)
    context_hash, request_hash = envelope_hashes(full)
    full, masked = paired_packets(full, m1.BASELINE_AGENT, expected_context=context_hash,
                                  expected_request=request_hash)
    masked["prior_decisions"] = []
    masked = m1._context(masked)
    with pytest.raises(Blocked, match="non-treatment"):
        verify_pair(full, masked, m1.BASELINE_AGENT)
    broken = m1._context({**full, "probe_slot": 2})
    with pytest.raises(Blocked, match="not an eligible"):
        paired_packets(broken, m1.BASELINE_AGENT, expected_context=broken["context_sha256"],
                       expected_request=m1.content_hash(broken))


def test_worst_cost_is_minimum_of_paired_differences_not_difference_of_minima():
    def score(base, stress, dd_base, dd_stress):
        return {"next_window": {
            name: {"metrics": {"total_return": r, "max_drawdown": dd}}
            for name, r, dd in (("base", base, dd_base), ("stress", stress, dd_stress))
        }}

    full = score(0.02, 0.06, 0.03, 0.08)
    masked = score(0.04, 0.0, 0.04, 0.07)
    result = paired_effect(full, masked)
    assert result["worst_cost_paired_return_lift"] == pytest.approx(-0.02)
    assert result["scenario_effects"]["stress"]["total_return"] == pytest.approx(0.06)
    assert result["scenario_effects"]["base"]["max_drawdown"] == pytest.approx(-0.01)
    assert result["scenario_effects"]["stress"]["max_drawdown"] == pytest.approx(0.01)
    assert result["no_paired_drawdown_increase_either_cost"] is False
    assert paired_effect(score(0.05, 0.02, 0.03, 0.07), masked)["no_paired_drawdown_increase_either_cost"]


def test_seeded_adoption_requires_eligible_same_state_probe_from_disabled_incumbent(synthetic):
    market, warmup, windows, _, _ = synthetic
    index = 2
    w, next_w = windows[index:index + 2]
    current = tuple(PolicyActivation(item.sessions[0], c.P0, allow_entries=i != index)
                    for i, item in enumerate(windows[:index + 1]))
    data = causal_prefix(market, w.sessions[-1])
    state = measure_settled(data, causal_prefix(market, windows[index - 1].sessions[-1]),
                            current, windows, warmup, index)
    assert state["matched_entry_feedback"]["factual_entries_enabled"] is False
    assert state["matched_entry_feedback"]["entries_off"]["base"]["total_return"] == (
        state["portfolio"]["base"]["metrics"]["total_return"]
    )
    candidate = PolicySpec(exit_sessions=5)
    evidence_id = "window:2:probe:1"
    probe = {
        "status": "measured", "eligible": True, "evidence_id": evidence_id, "policy": candidate.settings(),
        "policy_hash": m1.policy_hash(candidate), "parent_policy_hash": m1.policy_hash(c.P0),
        "change": {"field": "exit_sessions", "from": 10, "to": 5},
    }
    outcome = causal_prefix(market, next_w.sessions[-1])
    args = (outcome, current, windows, warmup, index, state["factual"], {"O0": (candidate, True)})
    with pytest.raises(Blocked, match="valid same-state"):
        assess_blinded(*args)
    for wrong_probe, wrong_citation in (({**probe, "eligible": False}, [evidence_id]), (probe, ["window:2:settled"])):
        with pytest.raises(Blocked, match="cited, eligible measured"):
            admit_measured_probe(data, current, windows, warmup, index, state, wrong_probe, wrong_citation)
    admission = admit_measured_probe(data, current, windows, warmup, index, state, probe, [evidence_id])
    admitted = assess_blinded(*args, admissions={"O0": admission})["O0"]
    assert not admitted["unchanged"]
    direct = c._evaluate(outcome, (*current, PolicyActivation(next_w.sessions[0], candidate)),
                         windows[0].sessions[0], next_w.sessions[-1], True)
    assert admitted["account_sha256"] == m1.content_hash(direct)


def test_terminal_window_control_and_receipt_mismatch_fail_closed(synthetic):
    market, warmup, windows, _, original = synthetic
    index = 6
    w, terminal = windows[index:index + 2]
    schedule = tuple(PolicyActivation(item.sessions[0], c.P0) for item in windows[:index + 1])
    state = measure_settled(causal_prefix(market, w.sessions[-1]),
                            causal_prefix(market, windows[index - 1].sessions[-1]),
                            schedule, windows, warmup, index)
    outcome = causal_prefix(market, terminal.sessions[-1])
    end = terminal.sessions[-1]
    score = assess_blinded(outcome, schedule, windows, warmup, index, state["factual"],
                           {"O0": (c.P0, True)}, terminal=True)["O0"]
    actual = c._evaluate(outcome, (*schedule, PolicyActivation(terminal.sessions[0], c.P0)),
                         windows[0].sessions[0], end, False)
    p0_next = c._evaluate(outcome, schedule[:1], windows[0].sessions[0], end, False)
    receipt = original["settlements"][-1]
    verify_outcome_identity(actual, p0_next, receipt)
    assert score["next_window"] == c._window_metrics(actual, terminal)
    with pytest.raises(Blocked, match="does not match"):
        verify_outcome_identity(actual, p0_next, {**receipt, "account_sha256": "9" * 64})


def test_receipt_shaped_engagement_sequence_keeps_adopted_policy_through_null_abstain():
    candidate = PolicySpec(breakout_sessions=30)
    adopt = {"window": 0, "activation_date": "2023-04-03", "action": "ADOPT",
             "policy": candidate.settings(), "policy_hash": m1.policy_hash(candidate),
             "new_entries_enabled_next_window": True}
    abstain = {"window": 1, "activation_date": "2023-07-03", "action": "ABSTAIN",
               "policy": candidate.settings(), "policy_hash": None, "new_entries_enabled_next_window": False}
    keep = {"window": 2, "activation_date": "2023-10-02", "action": "KEEP",
            "policy": candidate.settings(), "policy_hash": m1.policy_hash(candidate),
            "new_entries_enabled_next_window": True}
    assert recorded_action(abstain, candidate) == (candidate, False)
    yes = retained_schedule([adopt, abstain, keep], "2023-01-03", 3)
    assert [(p.policy, p.allow_entries) for p in yes] == [
        (c.P0, True), (candidate, True), (candidate, False), (candidate, True),
    ]
    for malicious in ({**abstain, "policy": c.P0.settings()}, {**abstain, "policy_hash": m1.policy_hash(candidate)}):
        with pytest.raises(Blocked, match="prior incumbent with a null policy hash"):
            recorded_action(malicious, candidate)
        with pytest.raises(Blocked, match="prior incumbent with a null policy hash"):
            retained_schedule([adopt, malicious, keep], "2023-01-03", 3)
