"""Synthetic-only exercise of a paired optional-probe loop.

No provider entry point. Never use the draft or synthetic receipts as paid approval.
"""
from __future__ import annotations

import json
import math
from collections import Counter
from copy import deepcopy
from dataclasses import asdict, dataclass
from decimal import Decimal
from hashlib import sha256
from itertools import product
from pathlib import Path
from statistics import fmean

from core import price_volume_agents as m1
from core.price_volume_model import _openrouter_route, budget_reservation
from core.price_volume_research import PolicyActivation, PolicySpec, research_utility
from core.selection import continuous as c
from scripts.paired_feedback_ablation import (
    CLAUSE,
    SCENARIOS,
    AdmittedProbe,
    Blocked,
    assess_blinded,
    choose_recency,
    envelope_hashes,
    grade_prediction,
    paired_effect,
    require,
    verify_pair,
)

SEED = "paired-feedback-synthetic-v1"


LIMIT = 108
FIXTURE = "synthetic-only/no-provider-dispatch/v1"
FULL, MASK = "A", "B"
METRICS = {
    "primary": "min(base,stress) of within-pair A minus B net return; mean of 3 pairs/state; 6 equally weighted states",
    "robust_lift_min": 0.001,
    "positive_states_min": 4,
    "bootstrap": {"draws": 10000, "lower_quantile": 0.025, "require_lower_above": 0.0,
                  "unit": "resample 3 pairs within each fixed state; conditional, not new markets"},
    "drawdown": "mean max window drawdown A <= B and A <= same-state continuation, each cost",
    "comparators": ["same-state continuation", "recency", "persist", "always-on", "same-start fixed P0"],
    "secondary": ["decision/probe distribution", "forecast verdict/coverage", "no-valid carry coverage",
                  "CAGR", "net return", "drawdown", "exposure", "fills", "metered calls/cost"],
    "incomplete": "block on missing, unmetered, unknown, or mismatched arm; no replacement draws",
}


def _rank(*fields: object) -> str:
    return sha256("|".join(map(str, (SEED, *fields))).encode()).hexdigest()


@dataclass(frozen=True)
class Episode:
    ordinal: int
    window: int
    draw: int
    arm: str

    @property
    def name(self) -> str:
        return f"episode:{self.ordinal:02d}"


def locked_order() -> tuple[Episode, ...]:
    states = tuple(range(1, 7))
    two_ab = set(sorted(states, key=lambda w: (_rank("order-balance", w), w))[:3])
    ab = {
        w: set(sorted((1, 2, 3), key=lambda d: (_rank("orientation", w, d), d))[: 2 if w in two_ab else 1])
        for w in states
    }
    pairs = sorted(product(states, (1, 2, 3)), key=lambda p: (_rank("pair-order", *p), p))
    return tuple(Episode(2 * i + j + 1, w, d, arm)
                 for i, (w, d) in enumerate(pairs)
                 for j, arm in enumerate("AB" if d in ab[w] else "BA"))


def ceiling(original: dict) -> dict:
    """Scale an offline fixture's per-call reservation to the fixed episode cap."""
    inputs, outputs = original["input_tokens_per_call"], original["output_tokens_per_call"]
    seconds = original["seconds_per_call"]
    require(all(type(value) is int and value > 0 for value in (inputs, outputs, seconds))
            and original.get("prior_dispatch_intents", 0) == 0, "invalid fresh fixture reservation")
    rate_in = Decimal(original["input_usd_per_million"])
    rate_out = Decimal(original["output_usd_per_million"])
    require(all(rate.is_finite() and rate >= 0 for rate in (rate_in, rate_out)), "invalid fixture rate")
    cost = (rate_in * inputs + rate_out * outputs) / 1_000_000
    approval = {**original, "total_tokens": (inputs + outputs) * LIMIT,
                "total_worker_seconds": seconds * LIMIT, "total_usd": str(cost * LIMIT)}
    last = budget_reservation(approval, LIMIT - 1)
    require(last == {"input_tokens": inputs, "output_tokens": outputs,
                     "cost_upper_bound_usd": str(cost), "seconds": seconds},
            "unexpected locked per-call ceiling")
    require((last["input_tokens"] + last["output_tokens"]) * LIMIT == approval["total_tokens"]
            and last["seconds"] * LIMIT == approval["total_worker_seconds"]
            and Decimal(last["cost_upper_bound_usd"]) * LIMIT == Decimal(approval["total_usd"]),
            "campaign ceiling is not an exact multiple")
    return approval


def mask_packet(full: dict, agent: dict, arm: str) -> dict:
    """Only after native packing. Shorter arm never recovers discarded history."""
    require(arm in {FULL, MASK}, "unknown treatment arm")
    require(full["diagnostic_scope"].count(CLAUSE) == 1, "wrong treatment descriptor count")
    mask = deepcopy(full)
    require(isinstance(mask["settled_account"].pop("matched_entry_feedback", None), dict),
            "no matched entry sidecar available")
    mask["diagnostic_scope"] = mask["diagnostic_scope"].replace(CLAUSE, "", 1)
    masked = m1._context(mask)
    if full["phase"] == m1.CONTINUOUS_NATIVE_OPTIONAL_PHASE:
        verify_pair(full, masked, agent)
    else:
        # A forced commitment used the third call, so there is no correction slot
        # to reserve. Native packing likewise reserves correction only on optional calls.
        require(full["phase"] == "continuous_commit" and full["probe_slot"] is None
                and full["remaining_probe_attempts"] == 0, "unexpected forced-commit packet")
        for request in (full, masked):
            envelope_hashes(request)
            require(len(m1.canonical_json_bytes({"agent": agent, "request": request})) <= m1.MAX_REQUEST_BYTES,
                    "packet exceeds frozen byte cap")
        restored = deepcopy(masked)
        restored["settled_account"]["matched_entry_feedback"] = full["settled_account"]["matched_entry_feedback"]
        restored["diagnostic_scope"] = full["diagnostic_scope"]
        require(m1._context(restored) == full, "a non-treatment field changed")
    return deepcopy(full) if arm == FULL else masked


@dataclass(frozen=True)
class DecisionState:
    index: int
    window: c.Window
    first_day: str
    schedule: tuple[PolicyActivation, ...]
    data: dict
    state: dict
    first_request: dict

    @property
    def incumbent(self) -> PolicyActivation:
        return self.schedule[-1]

    def packet(self, phase, probes, slot, agent, arm):
        full = c._request(
            phase, self.index, deepcopy(self.first_request["settled_account"]),
            deepcopy(self.first_request["prior_decisions"]), self.incumbent.policy, deepcopy(probes), slot,
            incumbent_entries_enabled=self.incumbent.allow_entries, agent=agent, optional_probes=True,
            recover_commitments=True,
        )
        if not probes and slot == 1:
            require(full == self.first_request, "first packet no longer reproduces exact receipt")
        return mask_packet(full, agent, arm)


def _probe(state: DecisionState, request: dict, raw: object, all_probes: list[dict]) -> dict:
    """Same scored sidecars as native recovery controller; admit the measured parent chain."""
    slot = request["probe_slot"]
    evidence = f"window:{state.index}:probe:{slot}"
    try:
        raw = c._optional_proposal(raw)
    except m1.InvalidWorkerOutput as exc:
        return {"evidence_id": evidence, "status": "invalid", "reason": str(exc)}
    parents = {key: PolicySpec(**policy) for key, policy in request["measured_policies"].items()}
    parent, candidate, reason = m1._resolve_sequential_action(raw, request, parents)
    if candidate is None:
        return {"evidence_id": evidence, "status": "invalid", "reason": reason}
    digest = m1.policy_hash(candidate)
    if digest == request["incumbent_policy_hash"] or any(p.get("policy_hash") == digest for p in all_probes):
        return {"evidence_id": evidence, "status": "duplicate", "reason": "policy already measured",
                "policy_hash": digest}
    args = (state.data, state.schedule, state.window, state.first_day, state.window.sessions[-1], True)
    # This preserves native metrics for both arms, even when an allowed probe
    # incidentally supplies information about the matched sidecar.
    parent_metrics = state.state["portfolio"] if parent == state.incumbent.policy and state.incumbent.allow_entries else (
        c._probe_metrics(*args, parent)
    )
    candidate_metrics = c._probe_metrics(*args, candidate)
    utility = research_utility(state.state["fixed_p0"], candidate_metrics)
    field = next(iter(raw["changes"]))
    return {
        "evidence_id": evidence, "status": "measured", "policy_hash": digest,
        "parent_policy_hash": m1.policy_hash(parent), "policy": candidate.settings(),
        "reason": utility["reason"], "metrics": candidate_metrics,
        "change": {"field": field, "from": parent.settings()[field], "to": candidate.settings()[field]},
        "prediction": raw["prediction"], "eligible": utility["reason"] == "eligible",
        "hypothesis_outcome": m1._hypothesis_outcome(
            {"response": raw}, research_utility(parent_metrics, candidate_metrics),
        ),
    }


class EpisodeTape:
    """Global journal/budget, opaque per-episode call identity; no arm metadata in model packet."""

    def __init__(self, tape, episode: Episode):
        self.tape = tape
        self.episode = episode
        self.used = 0
        self.corrections = 0
        self.receipts: list[dict] = []

    @property
    def dispatches(self):
        return self.tape.dispatches

    def record(self, kind, payload):
        self.tape.record(kind, {"episode": self.episode.name, **payload})

    def dispatch(self, call_id, request, agent, worker, limit, scratch):
        self.used += 1
        self.corrections += int(call_id.endswith(":correction"))
        require(self.used <= 3 and self.corrections <= 1, "episode call/correction limit exhausted")
        require(request["turn"] == self.episode.window
                and ("matched_entry_feedback" in request["settled_account"]) == (self.episode.arm == FULL)
                and request["diagnostic_scope"].count(CLAUSE) == int(self.episode.arm == FULL),
                "cross-window or cross-arm request")
        envelope_hashes(request)
        opaque_call = f"{self.episode.name}:{call_id}"
        result = self.tape.dispatch(opaque_call, request, agent, worker, limit, scratch)
        self.receipts.append({
            "call_id": opaque_call, "request_sha256": m1.content_hash(request),
            "context_sha256": request["context_sha256"], "result_sha256": m1.content_hash(result),
            "receipt_id": result["provider_response_id"], "usage": deepcopy(result["usage"]),
            "provider_cost_usd": result["provider_cost_usd"],
        })
        return result


def run_episode(tape: EpisodeTape, state: DecisionState, agent: dict, worker, scratch: Path) -> dict:
    """Native sequential action contract, clipped to a single frozen boundary."""
    index = state.index
    require(tape.episode.window == index, "wrong episode state")
    probes: list[dict] = []
    probe_sources: list[dict] = []
    for slot in (1, 2):
        request = state.packet(m1.CONTINUOUS_NATIVE_OPTIONAL_PHASE, probes, slot, agent, tape.episode.arm)
        call_id = f"window:{index}:decision:{slot}"
        result = tape.dispatch(call_id, request, agent, worker, LIMIT, scratch)
        wire = c._output(result)
        if not isinstance(wire, dict) or wire.get("context_sha256") != request["context_sha256"]:
            tape.record("continuous_blocked_choice", {"window": index, "reason": "stale context"})
            raise m1.CampaignBlocked("invalid continuous choice; further revelation is blocked")
        raw = c._native_optional_action(wire)
        if raw is None or raw.get("action") in ("KEEP", "ADOPT", "ABSTAIN"):
            break
        probe = _probe(state, request, raw, probes)
        tape.record("continuous_probe", probe)
        probes.append(probe)
        probe_sources.append({"slot": slot, "raw": raw})
    else:
        request = state.packet("continuous_commit", probes, None, agent, tape.episode.arm)
        call_id = f"window:{index}:choice"
        result = tape.dispatch(call_id, request, agent, worker, LIMIT, scratch)
        raw = c._output(result)

    action, chosen, call_id, raw, disposition = c._choose_with_recovery(
        tape, {"max_dispatches": LIMIT}, index, tape.used, call_id, request, result, raw, probes, agent, worker, scratch,
    )
    decision = {
        "status": "NO_VALID_COMMITMENT" if action is None else "MODEL_COMMITMENT",
        "disposition": disposition,
        "window": index,
        "call_id": f"{tape.episode.name}:{call_id}",
        "action": action,
        "policy": (state.incumbent.policy if chosen is None else chosen).settings(),
        "entries_enabled": state.incumbent.allow_entries if action is None else action != "ABSTAIN",
        "choice": None if action is None else raw,
        "calls": tape.used, "corrections": tape.corrections,
        "receipts": tape.receipts,
        "factual_sha256": m1.content_hash(state.state["factual"]),
        "prefix_sha256": state.window.prefix_sha256,
        "probes": probes, "probe_sources": probe_sources,
    }
    tape.record("paired_episode_committed", decision)
    return decision


def _mock_catalog(approval: dict) -> dict:
    """Pure fixture catalog, no live lookup; actual preflight is not implemented here."""
    return {"data": {"id": approval["model"], "endpoints": [{
        "tag": approval["endpoint"], "name": "offline fixture | " + approval["model_snapshot"],
        "supported_parameters": ["max_tokens", "response_format", "structured_outputs", "reasoning"],
        "context_length": approval["input_tokens_per_call"],
        "max_completion_tokens": approval["output_tokens_per_call"], "provider_name": "offline-mock",
        "pricing": {"prompt": str(Decimal(approval["input_usd_per_million"]) / 1_000_000),
                    "completion": str(Decimal(approval["output_usd_per_million"]) / 1_000_000), "request": "0"},
    }]}}


def _simulated_worker(script, episode: Episode, approval: dict):
    """Internally issue mock metering; script supplies only structured response data."""
    def worker(_agent, request, *, runtime, worker_dir):
        call_id = runtime["native_call_id"]
        require(call_id.startswith(episode.name + ":") and worker_dir, "fixture call identity missing")
        return {
            "status": "complete", "response": script(episode, request), "provider": "offline-mock",
            "route": approval["endpoint"], "catalog_attested_snapshot": approval["model_snapshot"],
            "response_model": approval["model_snapshot"], "provider_response_id": "fixture:" + call_id,
            "provider_cost_usd": "0", "elapsed_seconds": 0,
            "usage": {"input_tokens": 1, "output_tokens": 1},
        }
    return worker


def _meter_summary(receipts: list[dict]) -> dict:
    return {
        "settled_calls": len(receipts),
        **{k: sum(r["usage"].get(k, 0) for r in receipts)
           for k in ("input_tokens", "output_tokens", "cached_input_tokens")},
        "provider_cost_usd": str(sum((Decimal(r["provider_cost_usd"]) for r in receipts), Decimal(0))),
    }


class _ReplayOnlyTape(c._Tape):
    """Replay a completed, inode-bound fixture journal without appending any event."""

    def record(self, kind, payload):
        require(self.next_kind() is not None, "missing durable event; audit cannot append")
        return super().record(kind, payload)

    def dispatch(self, call_id, request, agent, worker, limit, scratch):
        settled, reserved, intent = m1._call_events(self.journal, call_id)
        require(self.next_kind() == "reserved" and reserved and intent is not None and settled is not None,
                "missing durable receipt; audit cannot reserve or dispatch")
        return super().dispatch(call_id, request, agent, worker, limit, scratch)


def _process_fixture(tape, identity, plan, order, states, agent, worker_for, scratch) -> dict:
    require(tape.consume("campaign_started") == {"schema_version": 1, "identity": identity},
            "paired journal identity differs from fixture plan")
    decisions = []
    by_arm = {FULL: [], MASK: []}
    all_receipts = []
    for episode in order:
        tape.record("paired_episode_started", {**asdict(episode), "episode": episode.name})
        result = run_episode(EpisodeTape(tape, episode), states[episode.window], agent, worker_for(episode), scratch)
        receipts = result["receipts"]
        require(len(receipts) == result["calls"] and all(
            r["receipt_id"] == "fixture:" + r["call_id"] and Decimal(r["provider_cost_usd"]) == 0 for r in receipts
        ), "fixture cannot masquerade as a metered provider call")
        by_arm[episode.arm].extend(receipts)
        all_receipts.extend(receipts)
        decisions.append({"episode": episode.name, **result})
    total = _meter_summary(all_receipts)
    require(len({row["receipt_id"] for row in all_receipts}) == total["settled_calls"] == tape.dispatches
            and len({row["call_id"] for row in all_receipts}) == tape.dispatches
            and total["input_tokens"] + total["output_tokens"] == tape.tokens
            and Decimal(total["provider_cost_usd"]) == tape.cost == 0, "receipt totals do not reconcile to tape")
    terminal = {
        "mode": FIXTURE, "status": "complete", "provider_calls": 0,
        "simulated_calls": tape.dispatches, "fixture_plan_sha256": plan["plan_sha256"],
        "commitments_sha256": m1.content_hash(decisions), "receipts_sha256": m1.content_hash(all_receipts),
        "score_identity_sha256": m1.content_hash(plan["score_identity"]),
        "metering": {"total": total, "by_arm": {arm: _meter_summary(rows) for arm, rows in by_arm.items()}},
    }
    tape.record("paired_dispatch_sealed", terminal)
    require(tape.next_kind() is None, "extra events follow paired seal")
    return {**terminal, "decisions": decisions}


def _fixture_scratch(output: Path, scratch: Path) -> None:
    require(scratch == scratch.resolve() and scratch.is_dir()
            and not scratch.is_relative_to(output) and not output.is_relative_to(scratch), "scratch must be separate")


def run_synthetic(output: Path, scratch: Path, states: dict[int, DecisionState], agent: dict, approval: dict,
                  script, fixture_approval_digest: str, *, windows: tuple, warmup: tuple,
                  limit_episodes: int = 36, fixture_catalog=None) -> dict:
    """Only fake metering. No worker injection or SDK/HTTP call on this path."""
    require(type(limit_episodes) is int and 1 <= limit_episodes <= 36, "invalid fixture episode count")
    order = locked_order()[:limit_episodes]
    require(all(row.window in states for row in order), "fixture lacks declared episode state")
    _fixture_scratch(output, scratch)
    catalog = _mock_catalog(approval) if fixture_catalog is None else deepcopy(fixture_catalog)
    plan = synthetic_plan(output, states, agent, approval, limit_episodes, windows=windows,
                          warmup=warmup, fixture_catalog=catalog)
    require(fixture_approval_digest == plan["plan_sha256"], "fixture plan/output binding mismatch")

    def preflight(_call_id, _agent, _request):
        require(_openrouter_route(catalog, approval, require_zero_request_fee=True) == "offline-mock",
                "mock catalog provider identity changed")

    with c._paid_journal(output, plan) as (journal, identity, mark):
        tape = c._Tape(journal, approval, before_dispatch=preflight, mark_paid_intent=mark)
        return _process_fixture(tape, identity, plan, order, states, agent,
                                lambda episode: _simulated_worker(script, episode, approval), scratch)


def _replay_fixture(output, scratch, states, agent, approval, fixture_approval_digest, fixture_catalog, windows, warmup):
    """Validate the canonical journal chain and authentic seal before outcome access."""
    _fixture_scratch(output, scratch)
    plan = synthetic_plan(output, states, agent, approval, 36, windows=windows, warmup=warmup,
                          fixture_catalog=fixture_catalog)
    require(plan["plan_sha256"] == fixture_approval_digest, "fixture plan/output binding mismatch")
    binding = c.paid_execution(output)
    require(Path(binding["journal"]).is_file() and Path(binding["claim"]).is_dir(),
            "audit requires the original completed bound output and claim")

    def never(*_args, **_kwargs):
        raise Blocked("no dispatch during read-only audit")

    with c._paid_journal(output, plan) as (journal, identity, _mark):
        with journal.connect() as conn:
            triggers = conn.execute(
                "SELECT name, sql FROM sqlite_master WHERE type='trigger' AND tbl_name='events'"
            ).fetchall()
            expected_triggers = {
                f"events_no_{op.lower()}": (
                    f"CREATE TRIGGER events_no_{op.lower()} BEFORE {op} ON events "
                    "BEGIN SELECT RAISE(ABORT, 'events are append-only'); END"
                ) for op in ("UPDATE", "DELETE")
            }
            require({" ".join(key.split()): " ".join(sql.split()).rstrip(";") for key, sql in triggers}
                    == expected_triggers, "append-only journal trigger identity or integrity changed")
            rows = conn.execute("SELECT payload_json FROM events ORDER BY sequence").fetchall()
            require(all(m1.canonical_json_bytes(json.loads(raw)).decode() == raw for raw, in rows),
                    "noncanonical durable receipt event")
        events = journal.read()
        require(bool(events) and events[-1]["event_type"] == "paired_dispatch_sealed"
                and sum(row["event_type"] == "paired_dispatch_sealed" for row in events) == 1,
                "original journal has no unique terminal paired dispatch seal")
        return _process_fixture(_ReplayOnlyTape(journal, approval), identity, plan, locked_order(),
                                states, agent, lambda _episode: never, scratch)


def scoring_identity(windows: tuple, warmup: tuple) -> dict:
    """Commit the entire chronology, including the last target, before any decision."""
    require(type(windows) is tuple and len(windows) == 8
            and all(isinstance(w, c.Window) and c._calendar(w.sessions)
                    and isinstance(w.prefix_sha256, str) and c._HASH.fullmatch(w.prefix_sha256) for w in windows)
            and c._calendar(warmup) and len(warmup) >= 200
            and c._calendar(warmup + tuple(day for w in windows for day in w.sessions)),
            "wrong scoring calendar or prefix identity")
    return {
        "windows": [{"sessions": list(w.sessions), "prefix_sha256": w.prefix_sha256} for w in windows], "warmup": list(warmup),
        "cost_scenarios": [asdict(s) for s in c.SCENARIOS],
        "targets": [
            {"decision_window": i, "target_window": i + 1,
             "activation": windows[i + 1].sessions[0], "target_end": windows[i + 1].sessions[-1],
             "target_prefix_sha256": windows[i + 1].prefix_sha256,
             "terminal": i + 1 == len(windows) - 1}
            for i in range(1, 7)
        ],
    }


def synthetic_plan(output: Path, states: dict[int, DecisionState], agent: dict, approval: dict,
                   limit_episodes: int, *, windows: tuple, warmup: tuple, fixture_catalog=None) -> dict:
    order = locked_order()[:limit_episodes]
    require(approval == ceiling(approval), "unexpected fixture budget")
    score_identity = scoring_identity(windows, warmup)
    for i in sorted({row.window for row in order}):
        state = states[i]
        require(state.index == i and state.window == windows[i] and state.first_day == windows[0].sessions[0]
                and tuple(a.session for a in state.schedule) == tuple(w.sessions[0] for w in windows[:i + 1]),
                "fixture state differs from committed chronology")
    plan = {
        "mode": FIXTURE, "approval": approval, "paid_execution": c.paid_execution(output),
        "fixture_catalog_sha256": m1.content_hash(
            _mock_catalog(approval) if fixture_catalog is None else fixture_catalog
        ),
        "episodes": [asdict(ep) for ep in order], "agent_sha256": m1.agent_hash(agent),
        "score_identity": score_identity,
        "state_identities": {
            str(i): {"request": m1.content_hash(states[i].first_request),
                     "factual": m1.content_hash(states[i].state["factual"]),
                     "prefix": states[i].window.prefix_sha256,
                     "schedule_sha256": m1.content_hash([asdict(a) for a in states[i].schedule])}
            for i in sorted({row.window for row in order})
        },
    }
    return {**plan, "plan_sha256": m1.content_hash(plan)}


def _independent_admission(state, decision, episode, agent) -> AdmittedProbe | None:
    """Rebuild native probe lineage from decisions, not simulator confidence flags."""
    recorded = decision["probes"]
    sources = decision["probe_sources"]
    require(len(recorded) == len(sources) <= 2, "invalid probe evidence count")
    proved: list[dict] = []
    for slot, (probe, raw) in enumerate(zip(recorded, sources, strict=True), 1):
        require(raw["slot"] == slot, "non-contiguous probe slot")
        packet = state.packet(m1.CONTINUOUS_NATIVE_OPTIONAL_PHASE, proved, slot, agent, episode.arm)
        rebuilt = _probe(state, packet, raw["raw"], proved)
        require(probe == rebuilt, "probe sidecar does not independently replay")
        proved.append(rebuilt)
    chosen = PolicySpec(**decision["policy"])
    if decision["action"] != "ADOPT":
        require(chosen == state.incumbent.policy, "non-ADOPT changed incumbent")
        return None
    choice = decision["choice"]
    admitted, = [p for p in proved if p.get("policy_hash") == m1.policy_hash(chosen)
                 and p.get("eligible") and p["evidence_id"] in choice["evidence_ids"]]
    # Native validation allows the second probe to extend a previously measured
    # one-field edit. The two measured, byte-identical rows above prove that
    # lineage, which the frozen scorer's historical one-edit helper did not need.
    return AdmittedProbe(admitted["policy_hash"], state.window.prefix_sha256,
                         m1.content_hash(state.state["factual"]), admitted["evidence_id"])


def _fixed_p0_reference(panel, state, windows):
    target = windows[state.index + 1]
    results = c._evaluate(panel, (*state.schedule, PolicyActivation(target.sessions[0], c.P0)),
                          state.first_day, target.sessions[-1], state.index + 1 < len(windows) - 1)
    require(c._complete(results), "incomplete same-start fixed-P0 reference")
    c._check_carry(state.state["factual"], results, state.window.sessions[-1], target.sessions[0])
    return c._window_metrics(results, target)


def score_sealed(sealed, states: dict, outcome_at, windows: tuple, warmup: tuple, agent: dict, *,
                 output: Path, scratch: Path, approval: dict, fixture_approval_digest: str,
                 fixture_catalog=None) -> dict:
    """Reproduce all 36 receipt-backed choices before even invoking the outcome loader."""
    order = locked_order()
    authentic = _replay_fixture(output, scratch, states, agent, approval, fixture_approval_digest,
                                fixture_catalog, windows, warmup)
    require(m1.canonical_json_bytes(sealed) == m1.canonical_json_bytes(authentic),
            "seal or decision summary conflicts with original canonical journal")
    decisions = authentic["decisions"]
    require(authentic["status"] == "complete" and authentic["mode"] == FIXTURE
            and authentic["provider_calls"] == 0 and len(decisions) == len(order)
            and authentic["score_identity_sha256"] == m1.content_hash(scoring_identity(windows, warmup))
            and authentic["commitments_sha256"] == m1.content_hash(decisions)
            and authentic["simulated_calls"] == sum(d["calls"] for d in decisions) <= LIMIT
            and [d["episode"] for d in decisions] == [ep.name for ep in order],
            "missing or mismatched complete decision seal; no scoring")

    # An independent causal admission check over ALL episodes runs before
    # opening any target window, even the first one.
    staged = {w: ({}, {}, []) for w in range(1, 7)}
    for ep, decision in zip(order, decisions, strict=True):
        w = ep.window
        state = states[w]
        require(decision["window"] == w and decision["factual_sha256"] == m1.content_hash(state.state["factual"])
                and decision["prefix_sha256"] == state.window.prefix_sha256
                and decision["status"] in {"MODEL_COMMITMENT", "NO_VALID_COMMITMENT"}
                and type(decision["entries_enabled"]) is bool
                and 1 <= decision["calls"] == len(decision["receipts"]) <= 3
                and 0 <= decision["corrections"] <= 1, "decision or custody mismatch")
        if decision["status"] == "NO_VALID_COMMITMENT":
            require(decision["action"] is None and decision["choice"] is None
                    and decision["entries_enabled"] is state.incumbent.allow_entries,
                    "invalid fallback changed permission or fabricated forecast")
        else:
            require(decision["action"] in {"ADOPT", "KEEP", "ABSTAIN"}
                    and decision["choice"]["action"] == decision["action"]
                    and decision["entries_enabled"] == (decision["action"] != "ABSTAIN"),
                    "commitment and permission disagree")
        # Independent blind order; no embedded arm label or dispatch order.
        opaque = _rank("score-blind", ep.name)
        actions, admissions, mapping = staged[w]
        actions[opaque] = PolicySpec(**decision["policy"]), decision["entries_enabled"]
        admission = _independent_admission(state, decision, ep, agent)
        if admission is not None:
            admissions[opaque] = admission
        mapping.append((opaque, ep, decision))

    pairs: dict[tuple[int, int], dict] = {}
    controls = {}
    secondary = []
    for w in range(1, 7):
        state = states[w]
        panel = outcome_at(w)
        # Validate the opened panel against the original sealed target identity;
        # recomputing an alternative digest cannot change the committed schedule.
        c._prefix(panel, warmup + tuple(day for prior in windows[:w + 2] for day in prior.sessions),
                  windows[:w + 2])
        actions, admissions, mapping = staged[w]
        for name, permission in (("recency", choose_recency(state.first_request)),
                                 ("persist", state.incumbent.allow_entries), ("always-on", True)):
            actions[name] = state.incumbent.policy, permission
        scored = assess_blinded(panel, state.schedule, windows, warmup, w, state.state["factual"],
                                dict(sorted(actions.items())), terminal=w + 1 == len(windows) - 1,
                                admissions=admissions)
        controls[str(w)] = {key: scored[key] for key in ("recency", "persist", "always-on")}
        controls[str(w)]["same-start-P0"] = _fixed_p0_reference(panel, state, windows)
        for opaque, ep, decision in mapping:
            answer = decision["choice"]
            pairs.setdefault((w, ep.draw), {})[ep.arm] = scored[opaque]
            secondary.append({"window": w, "draw": ep.draw, "arm": ep.arm,
                              "decision": decision["status"], "action": decision["action"],
                              "probes": Counter(p["status"] for p in decision["probes"]),
                              "calls": decision["calls"], "corrections": decision["corrections"],
                              "metering": _meter_summary(decision["receipts"]),
                              "forecast": grade_prediction(scored[opaque], answer["prediction"] if answer else None),
                              "score": scored[opaque]})
    return {**evaluate_pairs(pairs, controls, secondary), "metering": authentic["metering"]}


def evaluate_pairs(pairs: dict, controls: dict, coverage: list) -> dict:
    require(set(pairs) == set(product(range(1, 7), range(1, 4)))
            and all(set(row) == {FULL, MASK} for row in pairs.values()), "one or more fixed pairs are incomplete")
    effects = {k: paired_effect(arms[FULL], arms[MASK]) for k, arms in pairs.items()}
    require(all(math.isfinite(v) for row in effects.values() for scenario in row["scenario_effects"].values()
                for v in scenario.values()), "nonfinite per-scenario score")
    robust = [[effects[w, d]["worst_cost_paired_return_lift"] for d in range(1, 4)] for w in range(1, 7)]
    state_means = [fmean(values) for values in robust]
    mean = fmean(state_means)
    boot = []
    for b in range(10_000):
        boot.append(fmean(fmean(values[int(_rank("bootstrap", b, w, slot), 16) % 3] for slot in range(3))
                          for w, values in enumerate(robust, 1)))
    lower = sorted(boot)[int(0.025 * len(boot))]
    comparisons = {
        s: {
            "arm_drawdown": fmean(row["scenario_effects"][s]["max_drawdown"] for row in effects.values()),
            "continuation_drawdown": fmean(row[FULL]["vs_continue_incumbent"][s]["max_drawdown"]
                                           for row in pairs.values()),
        } for s in SCENARIOS
    }
    require(all(math.isfinite(val) for val in (mean, lower, *state_means))
            and all(math.isfinite(v) for dd in comparisons.values() for v in dd.values()),
            "nonfinite score cannot support verdict")
    positive_states = sum(val > 0 for val in state_means)
    gate = mean >= 0.001 and positive_states >= 4 and lower > 0 and all(
        dd["arm_drawdown"] <= 1e-12 and dd["continuation_drawdown"] <= 1e-12 for dd in comparisons.values()
    )
    return {
        "status": "synthetic_diagnostic_only", "states": 6, "pairs": 18,
        "state_robust_lifts": state_means, "mean_robust_lift": mean, "positive_states": positive_states,
        "conditional_bootstrap_lower_2_5pct": lower, "drawdown_differences": comparisons,
        "diagnostic_gate": gate,
        "pairs_scored": [{"window": w, "draw": d, **effects[w, d]} for w, d in sorted(effects)],
        "secondary": coverage, "controls": controls,
    }
