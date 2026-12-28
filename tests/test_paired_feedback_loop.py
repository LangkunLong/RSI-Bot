"""Hermetic, deterministic synthetic controls for the private paired runner."""

from __future__ import annotations

from collections import Counter
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import pytest

from core import price_volume_agents as m1
from core.price_volume_model import budget_reservation
from core.price_volume_research import PolicyActivation
from core.selection import continuous as c
from scripts.paired_feedback_ablation import Blocked, measure_settled
from scripts.paired_feedback_loop import (
    FULL,
    LIMIT,
    MASK,
    DecisionState,
    Episode,
    EpisodeTape,
    _independent_admission,
    _mock_catalog,
    _probe,
    ceiling,
    evaluate_pairs,
    locked_order,
    mask_packet,
    run_synthetic,
    score_sealed,
    synthetic_plan,
)
from tests.test_paired_feedback_ablation import FixtureTape, causal_prefix, synthetic as synthetic


AGENT = m1.BASELINE_AGENT
# Artificial transport identity and price envelope, unrelated to a paid run.
APPROVAL = {
    "provider": "openrouter", "model": "offline-fixture", "model_snapshot": "offline-fixture-snapshot",
    "endpoint": "offline-fixture-route", "input_tokens_per_call": 10_000,
    "output_tokens_per_call": 1_000, "seconds_per_call": 20,
    "input_usd_per_million": "1", "output_usd_per_million": "2",
}


def _response(packet, action, *, changes=None, parent=None, corrupt=None):
    optional = packet["phase"] == m1.CONTINUOUS_NATIVE_OPTIONAL_PHASE
    feedback = packet["sequential_feedback"]
    evidence = packet["evidence_ids"][:1]
    if feedback and feedback["evidence_id"] not in evidence:
        evidence.append(feedback["evidence_id"])
    unchanged = (action == "KEEP" and packet["incumbent_entries_enabled"]
                 or action == "ABSTAIN" and not packet["incumbent_entries_enabled"])
    branch = {"action": action, "policy_hash": packet["incumbent_policy_hash"] if action == "KEEP" else None}
    if action == "PROBE":
        branch = {"action": action, "parent_policy_hash": parent or packet["incumbent_policy_hash"],
                  "changes": changes or {"exit_sessions": 5}, "decision_impact": "Could change my final decision."}
    elif action == "ADOPT":
        admitted = next((p for p in reversed(packet["probes"]) if p.get("eligible")), None)
        branch["policy_hash"] = admitted["policy_hash"] if admitted else "1" * 64
        if admitted and admitted["evidence_id"] not in evidence:
            evidence.append(admitted["evidence_id"])
    common = {
        "context_sha256": packet["context_sha256"], "evidence_ids": evidence,
        "prediction": {"rationale": "Synthetic fixture.", "metric": "cagr", "direction": "increase",
                       "minimum_effect": 0 if unchanged else 0.01,
                       "prior_verdict": feedback["hypothesis_outcome"]["verdict"] if feedback else None},
    }
    if corrupt == "semantic":
        common["prediction"]["minimum_effect"] = 10
    elif corrupt == "context":
        common["context_sha256"] = "0" * 64
    return {**common, "decision": branch} if optional else {**common, **branch}


@pytest.fixture(scope="module")
def prepared(synthetic):
    market, warmup, windows, tape, result = synthetic
    states = {}
    for i in range(1, 7):
        end = windows[i].sessions[-1]
        data = causal_prefix(market, end)
        schedule = tuple(PolicyActivation(w.sessions[0], c.P0) for w in windows[:i + 1])
        scores = measure_settled(data, causal_prefix(market, windows[i - 1].sessions[-1]),
                                 schedule, windows, warmup, i)
        packet = tape.requests[f"window:{i}:decision:1"]
        states[i] = DecisionState(i, windows[i], windows[0].sessions[0], schedule, data, scores, packet)
        assert states[i].packet(m1.CONTINUOUS_NATIVE_OPTIONAL_PHASE, [], 1, AGENT, FULL) == packet
        assert result["settlements"][i]["account_sha256"] == m1.content_hash(scores["factual"])
    return states, market, warmup, windows


def _synthetic(tmp_path, prepared, script, n=1):
    states, _, warmup, windows = prepared
    scratch = tmp_path / "scratch"
    scratch.mkdir(exist_ok=True)
    budget = ceiling(APPROVAL)
    output = tmp_path / "output"
    plan = synthetic_plan(output, states, AGENT, budget, n, windows=windows, warmup=warmup)
    return run_synthetic(output, scratch, states, AGENT, budget, script, plan["plan_sha256"], limit_episodes=n, windows=windows, warmup=warmup)


def _events(tmp_path):
    return m1.CampaignJournal(tmp_path / "output").read()


def test_order_and_exact_ceiling():
    order = locked_order()
    assert len(order) == 36 and len({ep.name for ep in order}) == 36
    assert Counter(order[i].arm + order[i + 1].arm for i in range(0, 36, 2)) == {"AB": 9, "BA": 9}
    assert all((order[i].window, order[i].draw) == (order[i + 1].window, order[i + 1].draw)
               for i in range(0, 36, 2))
    assert Counter(ep.window for ep in order if ep.arm == FULL) == {i: 3 for i in range(1, 7)}
    for w in range(1, 7):
        assert sum(ep.window == w and ep.arm == FULL for ep in order[::2]) in {1, 2}
    approval = ceiling(APPROVAL)
    assert budget_reservation(approval, LIMIT - 1)["cost_upper_bound_usd"] == "0.012"
    with pytest.raises(m1.CampaignBlocked, match="cannot reserve"):
        budget_reservation(approval, LIMIT)


@pytest.mark.parametrize("probes", [0, 1, 2])
def test_exact_native_probe_paths_mask_each_slot_and_force_commit(prepared, tmp_path, probes):
    states, _, _, _ = prepared
    calls = []

    def script(ep, packet):
        calls.append((ep, deepcopy(packet)))
        assert ep.arm == FULL if "matched_entry_feedback" in packet["settled_account"] else ep.arm == MASK
        if packet["probe_slot"] is not None and packet["probe_slot"] <= probes:
            if packet["probe_slot"] == 2:
                first = packet["probes"][0]
                if first["status"] == "measured":
                    return _response(packet, "PROBE", changes={"volume_multiplier": 1.25},
                                     parent=first["policy_hash"])
            return _response(packet, "PROBE")
        return _response(packet, "KEEP")

    result = _synthetic(tmp_path, prepared, script, 2)
    assert result["provider_calls"] == 0 and result["simulated_calls"] == 2 * (probes + 1)
    assert [row["action"] for row in result["decisions"]] == ["KEEP", "KEEP"]
    assert len({e["payload"]["call_id"] for e in _events(tmp_path) if e["event_type"] == "dispatch_intent"}
               ) == result["simulated_calls"]
    per_arm = {arm: [packet for ep, packet in calls if ep.arm == arm] for arm in (FULL, MASK)}
    for a, b in zip(per_arm[FULL], per_arm[MASK], strict=True):
        assert mask_packet(a, AGENT, MASK) == b
        assert not ({"arm", "draw", "episode", "plan_sha256", "activation"} & set(a))
        assert a["settled_account"]["end"] == states[a["turn"]].window.sessions[-1]
    if probes == 2:
        assert per_arm[FULL][-1]["phase"] == "continuous_commit"
        assert result["decisions"][0]["probes"][1]["parent_policy_hash"] == (
            result["decisions"][0]["probes"][0]["policy_hash"]
        )


def test_masked_recovery_no_valid_carry_and_wrong_context_fail_closed(prepared, tmp_path):
    states, _, _, _ = prepared
    calls = []

    def script(ep, packet):
        calls.append((ep.arm, deepcopy(packet)))
        return _response(packet, "ABSTAIN", corrupt=(
            None if ep.arm == FULL and "correction" in packet else "semantic"
        ))

    result = _synthetic(tmp_path, prepared, script, 2)
    results = {ep.arm: row for ep, row in zip(locked_order()[:2], result["decisions"], strict=True)}
    assert results[FULL]["disposition"] == "corrected" and results[FULL]["action"] == "ABSTAIN"
    assert results[MASK]["status"] == "NO_VALID_COMMITMENT" and results[MASK]["choice"] is None
    assert results[MASK]["entries_enabled"] is states[locked_order()[0].window].incumbent.allow_entries
    assert all(("matched_entry_feedback" in req["settled_account"]) == (arm == FULL) for arm, req in calls)
    context_bad = tmp_path / "stale"
    context_bad.mkdir()
    with pytest.raises(m1.CampaignBlocked, match="invalid continuous choice"):
        _synthetic(context_bad, prepared, lambda ep, req: _response(req, "PROBE", corrupt="context"))
    assert len([e for e in _events(context_bad) if e["event_type"] == "dispatch_intent"]) == 1


def test_invalid_duplicate_and_adopt_without_eligible_measurement(prepared, tmp_path):
    states, _, _, _ = prepared

    def script(_ep, packet):
        if packet["probe_slot"] == 1:
            return _response(packet, "PROBE", changes={"exit_sessions": 999})
        if packet["probe_slot"] == 2:
            return _response(packet, "PROBE", changes={"exit_sessions": 10})
        return _response(packet, "ADOPT")

    result = _synthetic(tmp_path, prepared, script)
    row, = result["decisions"]
    assert [p["status"] for p in row["probes"]] == ["invalid", "invalid"]
    assert row["status"] == "NO_VALID_COMMITMENT" and row["disposition"] == "no_correction_slot"
    assert result["simulated_calls"] == 3

    other = tmp_path / "duplicate"
    other.mkdir()
    result = _synthetic(other, prepared, lambda _ep, p: _response(p, "PROBE" if p["probe_slot"] else "KEEP"))
    assert [p["status"] for p in result["decisions"][0]["probes"]] == ["measured", "duplicate"]


def test_two_step_adoption_has_independently_remeasured_lineage(prepared, tmp_path, monkeypatch):
    states, _, _, _ = prepared
    state = states[locked_order()[0].window]
    # Planted plant/null admission test, not evidence of strategy quality:
    # the first change and its child both measure the baseline metrics.
    planted = deepcopy(state.state["fixed_p0"])
    for row in planted.values():
        row["metrics"]["closed_trade_count"] = 1
    monkeypatch.setattr(c, "_probe_metrics", lambda *args: planted)

    def script(_ep, packet):
        if packet["probe_slot"] == 1:
            return _response(packet, "PROBE")
        if packet["probe_slot"] == 2:
            return _response(packet, "PROBE", parent=packet["probes"][0]["policy_hash"],
                             changes={"volume_multiplier": 1.25})
        return _response(packet, "ADOPT")

    result = _synthetic(tmp_path, prepared, script)
    episode, = locked_order()[:1]
    row, = result["decisions"]
    assert row["policy"]["exit_sessions"] == 5 and row["policy"]["volume_multiplier"] == 1.25
    assert row["action"] == "ADOPT"
    admitted = _independent_admission(state, row, episode, AGENT)
    assert admitted.policy_hash == m1.policy_hash(c.PolicySpec(**row["policy"]))
    wrong = deepcopy(row)
    wrong["probes"][1]["parent_policy_hash"] = row["probes"][1]["policy_hash"]
    with pytest.raises(Blocked, match="does not independently replay"):
        _independent_admission(state, wrong, episode, AGENT)


def test_native_full_arm_probe_receipt_parity(prepared, tmp_path):
    states, market, warmup, windows = prepared
    w = locked_order()[0].window

    class RecordingNative(FixtureTape):
        def dispatch(self, call_id, packet, agent, worker, limit, scratch):
            if packet["turn"] != w:
                return super().dispatch(call_id, packet, agent, worker, limit, scratch)
            self.requests[call_id] = deepcopy(packet)
            self.dispatches += 1
            return {"status": "complete", "response": _response(
                packet, "PROBE" if packet["probe_slot"] == 1 else "KEEP",
            )}

    control = RecordingNative()
    c._run(control, {"mode": c.NATIVE_RECOVERY_MODE, "plan_sha256": "a" * 64, "max_dispatches": 21},
           windows[:w + 2], warmup, AGENT, lambda day: causal_prefix(market, day), False, tmp_path)
    recorded_probe, = [payload for kind, payload in control.records if kind == "continuous_probe"]
    selected = states[w]
    # Native fixture completed previous no-op choices, so context and probe evidence must be exact.
    for slot in (1, 2):
        prior = [recorded_probe] if slot == 2 else []
        assert selected.packet(m1.CONTINUOUS_NATIVE_OPTIONAL_PHASE, prior, slot, AGENT, FULL) == (
            control.requests[f"window:{w}:decision:{slot}"]
        )
    first = selected.first_request
    normalized = c._native_optional_action(_response(first, "PROBE"))
    assert _probe(selected, first, normalized, []) == recorded_probe


def test_full_campaign_mock_seals_before_scorer_and_restart_is_zero_redispatch(prepared, tmp_path):
    states, market, warmup, windows = prepared
    requested, revealed = [], []

    def script(ep, packet):
        requested.append(ep.name)
        # One metered chosen action; masked branch may terminate differently.
        return _response(packet, "KEEP" if ep.arm == FULL else "ABSTAIN")

    def outcome(w):
        assert len(requested) == 36
        revealed.append(w)
        return causal_prefix(market, windows[w + 1].sessions[-1])

    output = _synthetic(tmp_path, prepared, script, 36)
    assert output["simulated_calls"] == len(requested) == 36 and output["provider_calls"] == 0
    approval = ceiling(APPROVAL)
    root = tmp_path / "output"
    seal_args = {"output": root, "scratch": tmp_path / "scratch", "approval": approval,
                 "fixture_approval_digest": synthetic_plan(root, states, AGENT, approval, 36, windows=windows, warmup=warmup)["plan_sha256"]}
    # Edit the supplied KEEP into ABSTAIN and recompute its unkeyed digest.
    # Also forge a no-calls summary despite matching the allocation length.
    changed = deepcopy(output)
    keep = next(row for row in changed["decisions"] if row["action"] == "KEEP")
    keep.update(action="ABSTAIN", entries_enabled=False)
    keep["choice"].update(action="ABSTAIN", policy_hash=None)
    changed["commitments_sha256"] = m1.content_hash(changed["decisions"])
    no_calls = deepcopy(output)
    for row in no_calls["decisions"]:
        row["calls"] = 0
    no_calls["simulated_calls"] = 0
    no_calls["commitments_sha256"] = m1.content_hash(no_calls["decisions"])
    for forged in ({**output, "decisions": output["decisions"][:-1]}, changed, no_calls):
        with pytest.raises(Blocked, match="conflicts with original canonical journal"):
            score_sealed(forged, states, outcome, windows, warmup, AGENT, **seal_args)
        assert revealed == []
    # Changing only the final scoring target, or one warm-up date, must
    # fail even if the caller recomputes the unkeyed fixture plan digest.
    changed_market = {**market, "bars": market["bars"].copy()}
    changed_market["bars"].loc[changed_market["bars"]["date"] >= windows[-1].sessions[0], "close"] *= 3
    from core.price_volume_research import research_prefix_digest

    substituted_panel = causal_prefix(changed_market, windows[-1].sessions[-1])
    swapped_target = (*windows[:-1], replace(windows[-1], prefix_sha256=research_prefix_digest(
        substituted_panel, windows[-1].sessions[-1],
    )))
    for w2, h2 in ((swapped_target, warmup), (windows, ("1900-01-01", *warmup[1:]))):
        for digest in (seal_args["fixture_approval_digest"],
                       synthetic_plan(root, states, AGENT, approval, 36, windows=w2, warmup=h2)["plan_sha256"]):
            with pytest.raises((Blocked, m1.CampaignBlocked)):
                score_sealed(output, states, outcome, w2, h2, AGENT,
                             **{**seal_args, "fixture_approval_digest": digest})
            assert revealed == []
    # Even against the unchanged approved calendar, a caller cannot substitute
    # the panel content of a target window: the native prefix check rejects it.
    def changed_panel(w):
        revealed.append(w)
        return substituted_panel if w == 6 else causal_prefix(market, windows[w + 1].sessions[-1])
    with pytest.raises(m1.CampaignBlocked, match="changed|prefix"):
        score_sealed(output, states, changed_panel, windows, warmup, AGENT, **seal_args)
    assert revealed == list(range(1, 7))
    revealed.clear()
    retest = _synthetic(tmp_path, prepared, lambda *args: pytest.fail("replayed settled dispatch"), 36)
    assert retest == output and len(requested) == 36
    scored = score_sealed(output, states, outcome, windows, warmup, AGENT, **seal_args)
    assert revealed == list(range(1, 7))
    assert scored["pairs"] == 18 and len(scored["secondary"]) == 36
    assert len(scored["controls"]) == 6 and "same-start-P0" in scored["controls"]["1"]
    assert scored["metering"] == {"total": {
        "settled_calls": 36, "input_tokens": 36, "output_tokens": 36,
        "cached_input_tokens": 0, "provider_cost_usd": "0",
    }, "by_arm": {arm: {
        "settled_calls": 18, "input_tokens": 18, "output_tokens": 18,
        "cached_input_tokens": 0, "provider_cost_usd": "0",
    } for arm in (FULL, MASK)}}

    # Fault injection in the disposable synthetic journal only.
    journal = m1.CampaignJournal(root)
    settled = journal.read("worker_settled")[0]
    settled["payload"]["result"]["usage"]["input_tokens"] += 1
    with journal.connect() as con:
        sql, = con.execute("SELECT sql FROM sqlite_master WHERE name = 'events_no_update'").fetchone()
        con.execute("DROP TRIGGER events_no_update")
        con.execute("UPDATE events SET payload_json = ? WHERE sequence = ?",
                    (m1.canonical_json_bytes(settled["payload"]).decode(), settled["sequence"]))
        con.execute(sql)
        con.commit()
    revealed.clear()
    with pytest.raises(m1.CampaignBlocked, match="continuous event does not replay: continuous_worker_receipt"):
        score_sealed(output, states, outcome, windows, warmup, AGENT, **seal_args)
    assert revealed == []


def test_uncertain_intent_and_tampered_plan_do_not_retry(prepared, tmp_path):
    states, _, warmup, windows = prepared
    count = 0

    def interrupted(_ep, _req):
        nonlocal count
        count += 1
        raise KeyboardInterrupt  # Not a settled transport failure; durable intent must remain unretried.

    with pytest.raises(KeyboardInterrupt):
        _synthetic(tmp_path, prepared, interrupted)
    with pytest.raises(m1.UncertainDispatch, match="never redispatch"):
        _synthetic(tmp_path, prepared, interrupted)
    assert count == 1
    output = tmp_path / "output"
    with pytest.raises(Blocked, match="fixture plan/output"):
        run_synthetic(output, tmp_path / "scratch", states, AGENT, ceiling(APPROVAL),
                      interrupted, "0" * 64, limit_episodes=1, windows=windows, warmup=warmup)
    assert count == 1


def test_unknown_usage_duplicate_receipt_and_call_cap_block(prepared, tmp_path, monkeypatch):
    states, _, _, _ = prepared
    dummy = m1.CampaignJournal(tmp_path / "meter", create_identity={"mode": "test"})
    tape = c._Tape(dummy, ceiling(APPROVAL))
    budget = budget_reservation(tape.approval, 0)
    good = {
        "provider_response_id": "unique", "provider": "fake", "route": APPROVAL["endpoint"],
        "catalog_attested_snapshot": APPROVAL["model_snapshot"], "response_model": APPROVAL["model"],
        "usage": {"input_tokens": 1, "output_tokens": 1}, "elapsed_seconds": 0, "provider_cost_usd": "0",
    }
    tape._meter(good, budget)
    for broken in (good, {**good, "provider_response_id": "2", "route": "fallback"},
                   {**good, "provider_response_id": "3", "provider_cost_usd": "NaN"},
                   {**good, "provider_response_id": "4", "provider_cost_usd": "0.39"}):
        with pytest.raises(m1.CampaignBlocked):
            tape._meter(broken, budget)

    original = m1._require_metered_result
    monkeypatch.setattr(m1, "_require_metered_result", lambda result, call: original({**result, "usage": None}, call))
    with pytest.raises(m1.CampaignBlocked, match="usage is unknown"):
        _synthetic(tmp_path, prepared, lambda _ep, req: _response(req, "KEEP"))
    assert len([e for e in _events(tmp_path) if e["event_type"] == "dispatch_intent"]) == 1

    w = locked_order()[0].window
    capped = EpisodeTape(c._Tape(dummy, ceiling(APPROVAL)), Episode(1, w, 1, FULL))
    capped.used = 3
    with pytest.raises(Blocked, match="call/correction limit"):
        capped.dispatch("next", states[w].first_request, AGENT, None, LIMIT, tmp_path)
    global_capped = c._Tape(dummy, ceiling(APPROVAL))
    global_capped.dispatches = LIMIT
    with pytest.raises(m1.CampaignBlocked, match="budget exhausted"):
        global_capped.dispatch("next", states[w].first_request, AGENT, None, LIMIT, tmp_path)


def test_future_or_cross_arm_context_cannot_reach_worker(prepared, tmp_path):
    states, market, warmup, windows = prepared
    w = 1
    state = states[w]
    changed = {**market, "bars": market["bars"].copy()}
    changed["bars"].loc[changed["bars"]["date"] > state.window.sessions[-1], "volume"] *= 9
    past = causal_prefix(changed, state.window.sessions[-1])
    pre = causal_prefix(changed, windows[w - 1].sessions[-1])
    twin = measure_settled(past, pre, state.schedule, windows, warmup, w)
    assert twin == state.state
    for arm in (FULL, MASK):
        assert replace(state, data=past, state=twin).packet(m1.CONTINUOUS_NATIVE_OPTIONAL_PHASE, [], 1, AGENT, arm) == (
            state.packet(m1.CONTINUOUS_NATIVE_OPTIONAL_PHASE, [], 1, AGENT, arm)
        )
    with pytest.raises(m1.CampaignBlocked, match="chronology"):
        measure_settled(changed, pre, state.schedule, windows, warmup, w)
    cross = EpisodeTape(None, Episode(1, w, 1, MASK))
    with pytest.raises(Blocked, match="cross-window or cross-arm"):
        cross.dispatch("call", state.first_request, AGENT, None, LIMIT, tmp_path)
    # Even if ciphertext/hash fields are rewritten, the altered first packet cannot reproduce native context.
    bad = m1._context({**state.first_request, "prior_decisions": []})
    with pytest.raises(Blocked, match="first packet"):
        replace(state, first_request={**bad, "context_sha256": "0" * 64}).packet(
            m1.CONTINUOUS_NATIVE_OPTIONAL_PHASE, [], 1, AGENT, FULL,
        )


def test_paired_effect_uses_six_states_both_costs_and_never_drops_pairs():
    def scored(base, stress, dd, continuation):
        return {
            "next_window": {s: {"metrics": {"total_return": r, "max_drawdown": dd}}
                            for s, r in (("base", base), ("stress", stress))},
            "vs_continue_incumbent": {s: {"max_drawdown": continuation} for s in ("base", "stress")},
        }

    pairs = {(w, d): {FULL: scored(0.04, 0.02, 0.03, 0), MASK: scored(0.03, 0.01, 0.04, 0)}
             for w in range(1, 7) for d in range(1, 4)}
    result = evaluate_pairs(pairs, {}, [])
    assert result["diagnostic_gate"] and result["mean_robust_lift"] == pytest.approx(0.01)
    # Raise one arm's stress difference far enough to defeat the per-scenario guard.
    pairs[1, 1][FULL] = scored(0.04, 0.02, 0.3, 0)
    assert not evaluate_pairs(pairs, {}, [])["diagnostic_gate"]
    del pairs[1, 1]
    with pytest.raises(Blocked, match="incomplete"):
        evaluate_pairs(pairs, {}, [])


def test_108_max_call_journal_and_unknown_mock_price_stop_before_reservation(prepared, tmp_path):
    states, _, warmup, windows = prepared
    approval = ceiling(APPROVAL)
    scratch = tmp_path / "tmp"
    scratch.mkdir()
    bad = _mock_catalog(approval)
    bad["data"]["endpoints"][0]["pricing"]["prompt"] = "0.000001000000000000000000000001"
    output = tmp_path / "bad-price"
    with pytest.raises(ValueError, match="price exceeds"):
        run_synthetic(output, scratch, states, AGENT, approval,
                      lambda *args: pytest.fail("worker started with unapproved price"),
                      synthetic_plan(output, states, AGENT, approval, 36, fixture_catalog=bad, windows=windows, warmup=warmup)["plan_sha256"],
                      fixture_catalog=bad, windows=windows, warmup=warmup)
    journal = m1.CampaignJournal(output)
    assert not journal.read("reserved") and not journal.read("dispatch_intent")
    output = tmp_path / "max"
    plan = synthetic_plan(output, states, AGENT, approval, 36, windows=windows, warmup=warmup)
    result = run_synthetic(output, scratch, states, AGENT, approval,
                           lambda _ep, p: _response(p, "PROBE", changes={"exit_sessions": 999})
                           if p["probe_slot"] else _response(p, "KEEP"), plan["plan_sha256"], windows=windows, warmup=warmup)
    assert result["simulated_calls"] == 108 and result["provider_calls"] == 0
    journal = m1.CampaignJournal(output)
    for k in ("reserved", "dispatch_intent", "worker_settled", "continuous_worker_receipt"):
        assert len(journal.read(k)) == 108
    claim = Path(c.paid_execution(output)["claim"])
    assert len((claim / "once.jsonl").read_bytes().splitlines()) == 109
