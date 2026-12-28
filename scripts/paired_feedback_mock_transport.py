"""Offline mock transport boundary for the paired feedback experiment.

No provider entry point. Only mock execution is enabled here; an independently
approved launcher must attest the authorized execution environment before it
can bind the existing native OpenRouter functions. This module never loads keys.
"""
from __future__ import annotations

from dataclasses import asdict
from decimal import Decimal
import json
from pathlib import Path

from core import price_volume_agents as m1
from core import price_volume_model as model
from core.selection import continuous as c
from scripts.paired_feedback_ablation import (
    envelope_hashes,
    require,
)
from scripts import paired_feedback_loop as paired

MOCK = "paired-native-boundary-mock/no-provider-dispatch/v1"
MOCK_PROVIDER = "offline-mock"

FIXTURE_CASES = frozenset({"normal", "bad_price", "wrong_route", "unknown", "unmetered", "duplicate", "broken"})


def _literal(path: Path) -> Path:
    require(path.is_absolute() and path == path.resolve(), "literal absolute path required")
    return path


def _separate(*paths: Path) -> None:
    for i, left in enumerate(paths):
        for right in paths[i + 1:]:
            require(not (left.is_relative_to(right) or right.is_relative_to(left)),
                    "protected source, custody, journal and scratch paths must be separate")


def _state_lock(state, agent) -> dict:
    request = state.packet(m1.CONTINUOUS_NATIVE_OPTIONAL_PHASE, [], 1, agent, paired.FULL)
    masked = paired.mask_packet(request, agent, paired.MASK)
    return {
        "window": state.index, "as_of": state.window.sessions[-1],
        "full": list(envelope_hashes(request)), "masked": list(envelope_hashes(masked)),
        "state_hashes": {"account_sha256": m1.content_hash(state.state["factual"]),
                         "input_prefix_sha256": state.window.prefix_sha256,
                         "p0_sha256": m1.content_hash(state.state["p0"])},
    }


def launch_provider(*_args, **_kwargs):
    """Deliberately disabled: a caller string/flag cannot attest the execution host."""
    raise m1.CampaignBlocked(
        "provider path disabled; requires independently approved native launcher and authorized environment"
    )


class _FixtureBoundary:
    """Module-owned deterministic stand-in, with no transport callback injection."""

    def __init__(self, plan, fixture_case):
        require(type(fixture_case) is str and fixture_case in FIXTURE_CASES, "unknown offline fixture case")
        require(plan["mode"] == MOCK and plan["fixture_case"] == fixture_case, "fixture plan/case differs")
        self.plan = plan
        self.case = fixture_case
        self.prepared = None

    def close(self):
        self.prepared = None

    def preflight(self, call_id, agent, request):
        require(self.prepared is None, "unused previous mock preflight")
        envelope_hashes(request)
        approval = self.plan["approval"]
        catalog = paired._mock_catalog(approval)
        if self.case == "bad_price":
            catalog["data"]["endpoints"][0]["pricing"]["prompt"] = str(Decimal(approval["input_usd_per_million"]) / 1_000_000 + Decimal("1e-28"))
        if self.case == "wrong_route":
            catalog["data"]["endpoints"][0]["name"] = "offline fixture | wrong-snapshot"
        provider = model._openrouter_route(catalog, approval, require_zero_request_fee=True)
        require(provider == MOCK_PROVIDER, "unexpected mock catalog provider")
        self.prepared = provider, m1.content_hash({"call_id": call_id, "agent": agent, "request": request})

    def _durable_intent(self, call_id, request, worker_dir):
        binding = self.plan["paid_execution"]
        journal = m1.CampaignJournal(Path(binding["output"]))
        intent, = journal.find("dispatch_intent", "call_id", call_id)
        reservation, = journal.find("reserved", "call_id", call_id)
        require(Path(worker_dir).is_relative_to(Path(self.plan["scratch"]))
                and intent["sequence"] > reservation["sequence"]
                and intent["payload"]["request_sha256"] == m1.content_hash(request),
                "expected exact reservation and durable intent before fixture worker")
        event = journal.read()[intent["sequence"] - 1]
        ledger = Path(binding["claim"]) / "once.jsonl"
        mark = m1.canonical_json_bytes({"intent_sha256": m1.content_hash(event)})
        require(ledger.read_bytes().splitlines(keepends=True)[-1:] == [mark],
                "durable sibling claim mark missing before fixture worker")

    def worker(self, agent, request, *, runtime, worker_dir):
        try:
            plan = self.plan
            call_id = runtime["native_call_id"]
            require(self.prepared == (MOCK_PROVIDER, m1.content_hash(
                {"call_id": call_id, "agent": agent, "request": request}
            )) and runtime["approval"] == plan["approval"]
                and runtime["model"] == plan["route"]["model"]
                and runtime["reasoning_effort"] == plan["route"]["reasoning_effort"],
                "prepared fixture request identity differs")
            require(not ({"arm", "draw", "episode", "plan_sha256", "activation"} & request.keys()),
                    "noncausal metadata reached fixture")
            self._durable_intent(call_id, request, worker_dir)
            if self.case == "unknown":
                raise KeyboardInterrupt
            if self.case == "broken":
                raise RuntimeError("fixture exception text must not enter journal")
            evidence = request["evidence_ids"][:1]
            prior = request["sequential_feedback"]
            if prior and prior["evidence_id"] not in evidence:
                evidence.append(prior["evidence_id"])
            choice = {"action": "KEEP", "policy_hash": request["incumbent_policy_hash"]}
            response = {
                "context_sha256": request["context_sha256"], "evidence_ids": evidence,
                "prediction": {"rationale": "Deterministic transport fixture.", "metric": "cagr",
                               "direction": "increase",
                               "minimum_effect": 0 if request["incumbent_entries_enabled"] else 0.01,
                               "prior_verdict": prior["hypothesis_outcome"]["verdict"] if prior else None},
                **({"decision": choice} if request["phase"] == m1.CONTINUOUS_NATIVE_OPTIONAL_PHASE else choice),
            }
            return {
                "status": "complete", "provider": MOCK_PROVIDER, "elapsed_seconds": 0.25,
                "provider_response_id": "adapter-mock:" + ("duplicate" if self.case == "duplicate" else call_id),
                "route": plan["approval"]["endpoint"], "catalog_attested_snapshot": plan["approval"]["model_snapshot"],
                "response_model": plan["approval"]["model_snapshot"], "provider_cost_usd": "0.002",
                "usage": (None if self.case == "unmetered" else
                          {"input_tokens": 900, "output_tokens": 200, "cached_input_tokens": 10}),
                "response": response,
            }
        except Exception as exc:
            # _dispatch_once journals error text. Never propagate transport
            # payload, response body, auth, or arbitrary exception strings.
            raise m1.CampaignBlocked(f"paired adapter worker failed: {type(exc).__name__}") from None
        finally:
            self.close()


def mock_plan(output, scratch, states, agent, approval, *, episodes=36, fixture_case="normal"):
    require(type(episodes) is int and 1 <= episodes <= 36, "invalid mock episode count")
    require(type(fixture_case) is str and fixture_case in FIXTURE_CASES, "unknown offline fixture case")
    require(type(states) is dict and all(type(w) is int and type(s) is paired.DecisionState for w, s in states.items())
            and type(agent) is dict and type(approval) is dict and approval == paired.ceiling(approval),
            "wrong fixed mock state, agent or budget")
    _separate(_literal(output), _literal(scratch))
    plan = {
        "mode": MOCK, "paid_execution": c.paid_execution(output), "scratch": str(scratch),
        "fixture_case": fixture_case,
        "episodes": [asdict(ep) for ep in paired.locked_order()[:episodes]],
        "states": {str(w): _state_lock(state, agent) for w, state in sorted(states.items())},
        "agent_sha256": m1.agent_hash(agent),
        "source": {"fixture": True, "paired_runner_sha256": m1.file_hash(Path(paired.__file__))},
        "approval": approval, "route": {
            k: approval[k] for k in ("model", "provider", "endpoint", "model_snapshot")
        } | {"reasoning_effort": "medium", "allow_fallbacks": False},
    }
    return {**plan, "plan_sha256": m1.content_hash(plan)}


def _audit_schema(journal) -> None:
    with journal.connect() as connection:
        actual = connection.execute(
            "SELECT name, sql FROM sqlite_master WHERE type='trigger' AND tbl_name='events'"
        ).fetchall()
        expected = {
            f"events_no_{op.lower()}": (
                f"CREATE TRIGGER events_no_{op.lower()} BEFORE {op} ON events "
                "BEGIN SELECT RAISE(ABORT, 'events are append-only'); END"
            ) for op in ("UPDATE", "DELETE")
        }
        require({name: " ".join(sql.split()).rstrip(";") for name, sql in actual} == expected,
                "append-only journal schema differs")
        require(all(m1.canonical_json_bytes(json.loads(raw)).decode() == raw for raw, in connection.execute(
            "SELECT payload_json FROM events ORDER BY sequence"
        ).fetchall()), "noncanonical journal event")


def _process(tape, identity, plan, states, agent, worker, scratch, *, audit):
    require(tape.consume("campaign_started") == {"schema_version": 1, "identity": identity},
            "journal identity differs from exact bound plan")
    episodes = [paired.Episode(**row) for row in plan["episodes"]]
    require(episodes == list(paired.locked_order()[:len(episodes)]) and episodes,
            "paired schedule differs")
    receipts, decisions = [], []
    by_arm = {paired.FULL: [], paired.MASK: []}
    for ep in episodes:
        tape.record("paired_episode_started", {**asdict(ep), "episode": ep.name})
        result = paired.run_episode(paired.EpisodeTape(tape, ep), states[ep.window], agent, worker, scratch)
        decisions.append({"episode": ep.name, **result})
        receipts.extend(result["receipts"])
        by_arm[ep.arm].extend(result["receipts"])
    total = paired._meter_summary(receipts)
    require(len(receipts) == len({r["call_id"] for r in receipts})
            == len({r["receipt_id"] for r in receipts}) == tape.dispatches <= paired.LIMIT
            and all(r["receipt_id"].startswith("adapter-mock:") for r in receipts)
            and total["input_tokens"] + total["output_tokens"] == tape.tokens
            and Decimal(total["provider_cost_usd"]) == tape.cost,
            "paired meter ledger does not reconcile")
    events = tape.journal.read()
    require(sum(row["event_type"] == "paired_dispatch_sealed" for row in events) == int(audit)
            or (not audit and tape.next_kind() == "paired_dispatch_sealed"), "invalid existing seal count")
    if events[-1]["event_type"] == "paired_dispatch_sealed":
        events = events[:-1]
    require(sum(row["event_type"] == "dispatch_intent" for row in events) == len(receipts),
            "receipt ledger does not cover exactly all intents")
    seal = {
        "mode": MOCK, "status": "complete", "provider_calls": 0, "simulated_calls": tape.dispatches,
        "all_registered_episodes": len(episodes) == 36,
        "approved_plan_sha256": plan["plan_sha256"], "journal_prefix_sha256": m1.content_hash(events),
        "commitments_sha256": m1.content_hash(decisions), "receipts_sha256": m1.content_hash(receipts),
        "metering": {"total": total, "by_arm": {key: paired._meter_summary(rows) for key, rows in by_arm.items()}},
    }
    tape.record("paired_dispatch_sealed", seal)
    require(tape.next_kind() is None, "unexpected events after seal")
    return {**seal, "decisions": decisions}


def run_mock(output, scratch, states, agent, approval, approved_digest, *, episodes=36, fixture_case="normal"):
    """Own the offline fixture completely; no caller-supplied worker or I/O."""
    plan = mock_plan(output, scratch, states, agent, approval, episodes=episodes, fixture_case=fixture_case)
    require(approved_digest == plan["plan_sha256"], "missing exact mock plan approval")
    require(scratch.is_dir(), "private scratch must exist")
    with c._paid_journal(output, plan) as (journal, identity, mark):
        _audit_schema(journal)
        boundary = _FixtureBoundary(plan, fixture_case)
        try:
            tape = c._Tape(journal, approval, before_dispatch=boundary.preflight, mark_paid_intent=mark)
            return _process(tape, identity, plan, states, agent, boundary.worker, scratch, audit=False)
        finally:
            boundary.close()


def audit_mock(output, scratch, states, agent, approval, approved_digest, *, episodes=36, fixture_case="normal"):
    plan = mock_plan(output, scratch, states, agent, approval, episodes=episodes, fixture_case=fixture_case)
    require(approved_digest == plan["plan_sha256"], "bad audit plan digest")
    binding = plan["paid_execution"]
    require(Path(binding["journal"]).is_file() and Path(binding["claim"]).is_dir(),
            "audit will not create a journal or claim")

    def no_worker(*_args, **_kwargs):
        raise m1.CampaignBlocked("audit cannot invoke a worker")

    with c._paid_journal(output, plan) as (journal, identity, _mark):
        _audit_schema(journal)
        rows = journal.read()
        require(rows[-1]["event_type"] == "paired_dispatch_sealed"
                and sum(row["event_type"] == "paired_dispatch_sealed" for row in rows) == 1,
                "audit requires a complete unique original seal")
        return _process(paired._ReplayOnlyTape(journal, approval), identity, plan,
                        states, agent, no_worker, scratch, audit=True)
