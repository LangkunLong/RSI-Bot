"""Chronological research controller using the native evaluator.

The fixture entry point remains offline. The private native adapter seals
its own input custody and approval; neither path executes orders.
"""

from __future__ import annotations

import json
import os
import platform
import re
import sqlite3
import stat
from collections import Counter
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import date
from decimal import Decimal, InvalidOperation
from math import fsum
from pathlib import Path
from tempfile import mkdtemp
from typing import Any
from uuid import uuid4

import numpy as np
import pandas as pd

from core import price_volume_agents as m1
from core.selection import composable_continuous as cmp
from core.selection import evidence_provenance as ep
from core.price_volume_episodes import ResearcherArtifact
from core.price_volume_model import budget_reservation
from core.price_volume_research import (
    BASE_COST_SCENARIO,
    INITIAL_EQUITY_USD,
    STRESS_COST_SCENARIO,
    PolicyActivation,
    PolicySpec,
    evaluate_policy_schedule,
    research_prefix_digest,
    research_utility,
)

P0 = PolicySpec()
SCENARIOS = (BASE_COST_SCENARIO, STRESS_COST_SCENARIO)
MAX_DECISIONS = 8
_MAX_PROBE_ATTEMPTS = 2
_OPTIONAL_FIXTURE_MODE = "offline_optional_fixture/v2"
_COMPOSABLE_FIXTURE_MODE = "offline_composable_fixture/v1"
NATIVE_OPTIONAL_MODE = "native_optional_development_replay/v2"
NATIVE_RECOVERY_MODE = "native_optional_development_replay/v3"
NATIVE_COMPOSABLE_MODE = "native_composable_development_replay/v1"
NATIVE_MATCHED_CONTROL_MODE = "native_composable_matched_control/v1"
RECOVERY_POLICY = {"max_calls_per_decision": 3, "max_corrections_per_decision": 1,
                   "invalid_commitment_fallback": "carry_forward"}
_CORRECTION_REASON_CHARS = 128
_NO_VALID_COMMITMENT = "NO_VALID_COMMITMENT"
_FIXTURE_RUNTIME = {"model": "offline-fixture", "reasoning_effort": "none"}
_HASH = re.compile(r"[a-f0-9]{64}")
_PROVIDER_EVENTS = ("worker_started", "worker_settled", "worker_failed")


@dataclass(frozen=True)
class Window:
    """Exact exchange sessions and causal input digest ending at the last close."""

    sessions: tuple[str, ...]
    prefix_sha256: str


def _calendar(sessions: tuple[str, ...]) -> bool:
    return (
        type(sessions) is tuple and bool(sessions)
        and all(type(day) is str and date.fromisoformat(day).isoformat() == day for day in sessions)
        and tuple(sorted(set(sessions))) == sessions
    )


def _plan(warmup: tuple[str, ...], windows: tuple[Window, ...], researcher: ResearcherArtifact) -> dict[str, Any]:
    if type(windows) is not tuple or not 2 <= len(windows) <= MAX_DECISIONS + 1:
        raise ValueError("one bootstrap window and one to eight decisions are required")
    if not all(
        isinstance(w, Window) and _calendar(w.sessions)
        and isinstance(w.prefix_sha256, str) and _HASH.fullmatch(w.prefix_sha256)
        for w in windows
    ):
        raise ValueError("invalid window calendar or prefix identity")
    if not _calendar(warmup) or len(warmup) < 200 or not _calendar(
        warmup + tuple(day for w in windows for day in w.sessions)
    ):
        raise ValueError("a disjoint chronology and at least 200 warmup sessions are required")
    if windows[-1].sessions[-1] >= m1.PANEL_RANGES["audit"][0]:
        raise ValueError("offline development replay must end before the reserved audit period")
    core = Path(__file__).resolve().parents[1]
    sources = (
        "selection/continuous.py", "price_volume_agents.py", "price_volume_episodes.py",
        "price_volume_model.py", "price_volume_research.py", "backtest_fills.py",
    )
    return {
        "contract": m1.CONTINUOUS_CONTRACT,
        "mode": "offline_fixture",
        "source_hashes": {name: m1.file_hash(core / name) for name in sources},
        "runtime": {
            "python": platform.python_version(), "sqlite": sqlite3.sqlite_version,
            "numpy": np.__version__, "pandas": pd.__version__,
        },
        "warmup": list(warmup), "windows": [asdict(window) for window in windows],
        "researcher_sha256": researcher.sha256,
        "initial_policy": P0.settings(), "grammar": {k: list(v) for k, v in m1.STRATEGY_GRAMMAR.items()},
        "risk": "native-p0-activity-and-drawdown/v1",
        "cost_scenarios": [asdict(s) for s in SCENARIOS],
        "route": _FIXTURE_RUNTIME,
        "probes_per_decision": _MAX_PROBE_ATTEMPTS, "max_dispatches": (_MAX_PROBE_ATTEMPTS + 1) * (len(windows) - 1),
        "max_provider_cost_usd": "0",
    }


def plan_replay(
    warmup: tuple[str, ...], windows: tuple[Window, ...], researcher: ResearcherArtifact,
) -> dict[str, Any]:
    plan = _plan(warmup, windows, researcher)
    return {**plan, "plan_sha256": m1.content_hash(plan)}


def plan_optional_replay(
    warmup: tuple[str, ...], windows: tuple[Window, ...], researcher: ResearcherArtifact,
) -> dict[str, Any]:
    """Pin the distinct offline contract without changing the fixed replay plan."""
    plan = _plan(warmup, windows, researcher)
    plan["mode"] = _OPTIONAL_FIXTURE_MODE
    plan["max_probe_attempts_per_decision"] = plan.pop("probes_per_decision")
    return {**plan, "plan_sha256": m1.content_hash(plan)}


def plan_composable_replay(warmup, windows, researcher):
    plan = _plan(warmup, windows, researcher)
    plan["mode"] = _COMPOSABLE_FIXTURE_MODE
    plan["strategy_space"] = cmp.SPACE
    plan["max_probe_attempts_per_decision"] = plan.pop("probes_per_decision")
    plan["commitment_recovery"] = RECOVERY_POLICY.copy()
    core = Path(__file__).resolve().parents[1]
    plan["source_hashes"].update({
        name: m1.file_hash(core / name) for name in ("entry_expression.py", "selection/composable_continuous.py")
    })
    return {**plan, "plan_sha256": m1.content_hash(plan)}


def paid_execution(output: Path) -> dict[str, str]:
    """Bind a paid approval to one literal output and its independent claim directory."""
    if not output.is_absolute() or not output.name or output != output.resolve():
        raise ValueError("use a literal absolute paid output path, not an alias")
    return {
        "schema": "rsi-204-once/v1",
        "output": str(output),
        "journal": str(output / "events.sqlite3"),
        "claim": str(output.with_name(f".{output.name}.rsi-204-claim")),
    }


def _regular_identity(path: Path) -> tuple[int, int]:
    item = path.lstat()
    if not stat.S_ISREG(item.st_mode) or item.st_nlink != 1:
        raise m1.CampaignBlocked("paid claim and journal must be original plain files")
    return item.st_dev, item.st_ino


def _sync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


@contextmanager
def _paid_journal(output: Path, plan: dict[str, Any]):
    binding = paid_execution(output)
    digest = plan["plan_sha256"]
    if plan.get("paid_execution") != binding or m1.content_hash(
        {key: value for key, value in plan.items() if key != "plan_sha256"}
    ) != digest:
        raise m1.CampaignBlocked("paid execution does not match the approved output and digest")

    claim = Path(binding["claim"])
    database = Path(binding["journal"])
    ledger = claim / "once.jsonl"
    if not output.parent.is_dir() or claim != claim.resolve() or database != database.resolve():
        raise m1.CampaignBlocked("paid claim and journal require literal paths in an existing parent directory")

    if not claim.exists() and database.exists():
        raise m1.CampaignBlocked("paid claim is missing for an existing journal; no restart")
    try:
        claim.mkdir(mode=0o700)
    except FileExistsError:
        fresh = False
        if not stat.S_ISDIR(claim.lstat().st_mode):
            raise m1.CampaignBlocked("paid claim path is not its original directory") from None
        if not output.is_dir():
            raise m1.CampaignBlocked(
                "paid claim exists but its original journal directory is missing; no restart"
            ) from None
    else:
        fresh = True
        _sync_directory(claim.parent)

    # Hold the sibling lock even if the output directory disappears.
    with m1.campaign_lock(claim), m1.campaign_lock(output):
        try:
            if fresh:
                nonce = uuid4().hex
                journal = m1.CampaignJournal(output, create_identity={**plan, "paid_journal_id": nonce})
                header = {"approved_plan": digest, "journal_id": nonce, "journal_inode": _regular_identity(database)}
                with ledger.open("xb") as stream:
                    stream.write(m1.canonical_json_bytes(header))
                    stream.flush()
                    os.fsync(stream.fileno())
                for folder in (claim, output, output.parent):
                    _sync_directory(folder)
            identity = _regular_identity(database)
            ledger_identity = _regular_identity(ledger)
            if not fresh:
                journal = m1.CampaignJournal(output)
            with journal.connect() as connection:
                if connection.execute("PRAGMA quick_check").fetchall() != [("ok",)]:
                    raise m1.CampaignBlocked("paid journal integrity check failed")
            claimed = ledger.read_bytes()
            rows = claimed.splitlines(keepends=True)
            header = json.loads(rows[0])
            nonce = header.get("journal_id") if isinstance(header, dict) else None
            if not isinstance(nonce, str) or not re.fullmatch(r"[a-f0-9]{32}", nonce) or rows[0] != (
                m1.canonical_json_bytes({"approved_plan": digest, "journal_id": nonce, "journal_inode": identity})
            ):
                raise m1.CampaignBlocked("paid claim does not match the approved digest or original journal")
        except (OSError, sqlite3.Error, ValueError, IndexError) as exc:
            raise m1.CampaignBlocked("paid claim or original journal is missing, incomplete or corrupt; no restart") from exc

        def intent_marks():
            return b"".join(
                m1.canonical_json_bytes({"intent_sha256": m1.content_hash(event)})
                for event in journal.read("dispatch_intent")
            )

        if claimed != rows[0] + intent_marks():
            raise m1.CampaignBlocked("paid claim and journal dispatch history differ; no restart")

        def mark_paid_intent() -> None:
            nonlocal claimed
            # The journal intent is already durable. Record the same prefix independently
            # before transport, so restoring a stale journal cannot restore the budget.
            if (
                _regular_identity(database) != identity or _regular_identity(ledger) != ledger_identity
                or ledger.read_bytes() != claimed
            ):
                raise m1.CampaignBlocked("paid claim or journal changed; no dispatch")
            updated = rows[0] + intent_marks()
            line = updated[len(claimed):]
            if not updated.startswith(claimed) or len(line.splitlines()) != 1:
                raise m1.CampaignBlocked("paid intent does not extend the claimed history")
            with os.fdopen(os.open(ledger, os.O_WRONLY | os.O_APPEND | os.O_NOFOLLOW), "wb") as stream:
                opened = os.fstat(stream.fileno())
                if (opened.st_dev, opened.st_ino) != ledger_identity:
                    raise m1.CampaignBlocked("paid claim was replaced; no dispatch")
                stream.write(line)
                stream.flush()
                os.fsync(stream.fileno())
            claimed = updated

        yield journal, {**plan, "paid_journal_id": nonce}, mark_paid_intent


class _Tape:
    """Verify old events in chronological order, appending only at the tail."""

    def __init__(self, journal: m1.CampaignJournal, approval=None, before_dispatch=None, mark_paid_intent=None,
                 strategy_space=None, matched_evidence_bytes=None):
        self.journal = journal
        self.approval = approval
        self.before_dispatch = before_dispatch
        self.mark_paid_intent = mark_paid_intent
        self.strategy_space = strategy_space
        self.matched_evidence_bytes = matched_evidence_bytes
        self.dispatches = 0
        self.provider_ids: set[str] = set()
        self.dated_responses = 0
        self.cost = Decimal(0)
        self.tokens = 0
        self.events = journal.read()
        self.index = 0
        if any(event["sequence"] != i for i, event in enumerate(self.events, 1)):
            raise m1.CampaignBlocked("continuous journal has a sequence gap")

    def next_kind(self) -> str | None:
        return self.events[self.index]["event_type"] if self.index < len(self.events) else None

    def consume(self, kind: str) -> dict[str, Any]:
        if self.next_kind() != kind:
            raise m1.CampaignBlocked(f"missing or misplaced continuous event: {kind}")
        event = self.events[self.index]
        self.index += 1
        return event["payload"]

    def record(self, kind: str, payload: dict[str, Any]) -> None:
        if self.next_kind() is None:
            self.journal.append(kind, payload)
        elif m1.content_hash(self.consume(kind)) != m1.content_hash(payload):
            raise m1.CampaignBlocked(f"continuous event does not replay: {kind}")

    def dispatch(
        self, call_id: str, request: dict[str, Any], agent: dict[str, Any],
        worker: Callable[..., dict[str, Any]], limit: int, scratch: Path,
    ) -> dict[str, Any]:
        if request.get("strategy_space") != self.strategy_space or request.get("matched_evidence_bytes") != self.matched_evidence_bytes:
            raise m1.CampaignBlocked("request strategy space does not match locked plan")
        identity = {"call_id": call_id, "request_sha256": m1.content_hash(request)}
        runtime = _FIXTURE_RUNTIME
        budget = None
        if self.approval is not None:
            if self.dispatches >= limit:
                raise m1.CampaignBlocked("continuous model call budget exhausted")
            runtime = {"model": self.approval["model"], "reasoning_effort": "medium"}
            budget = budget_reservation(self.approval, self.dispatches)
        if self.next_kind() == "reserved":
            if self.consume("reserved") != identity:
                raise m1.CampaignBlocked("continuous dispatch reservation does not match")
            if self.next_kind() is not None:
                intent = {**identity, "request": request, "agent": agent, "agent_hash": m1.agent_hash(agent),
                          **runtime, "budget_reservation": budget}
                if self.consume("dispatch_intent") != intent:
                    raise m1.CampaignBlocked("continuous dispatch intent does not match")
                if self.next_kind() == "worker_started":
                    started = self.consume("worker_started")
                    if started.get("call_id") != call_id or type(started.get("pid")) is not int:
                        raise m1.CampaignBlocked("unexpected worker start identity")
                if self.next_kind() in _PROVIDER_EVENTS[1:]:
                    kind = self.next_kind()
                    actual = self.consume(kind)
                    if actual.get("call_id") != call_id or set(actual) != {"call_id", "result"}:
                        raise m1.CampaignBlocked("continuous worker settlement does not match")
                    if kind == "worker_failed":
                        raise m1.CampaignBlocked(f"continuous worker failed for {call_id}; no retry")
                elif self.next_kind() is not None:
                    raise m1.CampaignBlocked("unsettled dispatch precedes another event")
        elif self.next_kind() is not None:
            raise m1.CampaignBlocked("unexpected event before dispatch")
        if any(len(self.journal.find(kind, "call_id", call_id)) > 1 for kind in (
            "reserved", "dispatch_intent", *_PROVIDER_EVENTS,
        )) or sum(len(self.journal.find(kind, "call_id", call_id)) for kind in _PROVIDER_EVENTS[1:]) > 1:
            raise m1.CampaignBlocked("duplicate continuous dispatch receipt")

        def detached_worker(agent, request, **kwargs):
            # Own both sides of the callback boundary: a reused fixture object
            # must not change earlier evidence or commitments after settlement.
            envelope = json.loads(m1.canonical_json_bytes({"agent": agent, "request": request}))
            if self.mark_paid_intent is not None:
                self.mark_paid_intent()
            result = worker(envelope["agent"], envelope["request"], **kwargs)
            return json.loads(m1.canonical_json_bytes(result))

        # _dispatch_once reserves durably, reuses only matching metered settlements,
        # and refuses to re-dispatch an ambiguous intent after interruption.
        result = m1._dispatch_once(
            self.journal, call_id=call_id, request=request, agent=agent, worker=detached_worker,
            runtime={
                **runtime, "worker_dir_factory": lambda: mkdtemp(dir=scratch),
                **({"approval": self.approval, "native_call_id": call_id} if self.approval is not None else {}),
                "cleanup_worker_dirs": True,
                **({"strategy_space": self.strategy_space} if self.strategy_space is not None else {}),
                **({"matched_evidence_bytes": self.matched_evidence_bytes} if self.matched_evidence_bytes is not None else {}),
            },
            comparison_limit=limit,
            before_dispatch=(
                None if self.before_dispatch is None else lambda: self.before_dispatch(call_id, agent, request)
            ),
        )
        # A durable, metered return is not necessarily a successful response.
        if result.get("status") != "complete":
            raise m1.CampaignBlocked(f"continuous worker failed for {call_id}; no retry")
        if self.approval is None:
            if result.get("provider_cost_usd") != "0":
                raise m1.CampaignBlocked("offline fixture requires known zero provider cost")
        else:
            self._meter(result, budget)
        self.record("continuous_worker_receipt", {"call_id": call_id, "result_sha256": m1.content_hash(result)})
        return result


    def _meter(self, result: dict[str, Any], budget: dict[str, Any]) -> None:
        approval = self.approval
        response_id = result.get("provider_response_id")
        if (
            not isinstance(response_id, str) or not response_id or response_id in self.provider_ids
            or not isinstance(result.get("provider"), str) or not result["provider"]
            or result.get("route") != approval["endpoint"]
            or result.get("catalog_attested_snapshot") != approval["model_snapshot"]
            or result.get("response_model") not in (approval["model"], approval["model_snapshot"])
        ):
            raise m1.CampaignBlocked("unknown, mismatched or duplicate native provider receipt; no retry")
        try:
            raw_cost = result["provider_cost_usd"]
            if not isinstance(raw_cost, str):
                raise ValueError
            cost = Decimal(raw_cost)
        except (InvalidOperation, KeyError, ValueError) as exc:
            raise m1.CampaignBlocked("native provider cost is unknown; no retry") from exc
        use = result["usage"]
        elapsed = result.get("elapsed_seconds")
        if (
            type(elapsed) not in (int, float) or not 0 <= elapsed <= budget["seconds"]
            or not cost.is_finite() or not 0 <= cost <= Decimal(budget["cost_upper_bound_usd"])
            or use["input_tokens"] > budget["input_tokens"] or use["output_tokens"] > budget["output_tokens"]
            or self.cost + cost > Decimal(approval["total_usd"])
            or self.tokens + use["input_tokens"] + use["output_tokens"] > approval["total_tokens"]
        ):
            raise m1.CampaignBlocked("native worker usage exceeds the locked budget; no retry")
        self.cost += cost
        self.tokens += use["input_tokens"] + use["output_tokens"]
        self.provider_ids.add(response_id)
        self.dated_responses += result["response_model"] == approval["model_snapshot"]
        self.dispatches += 1


def _prefix(
    data: dict[str, Any], sessions: tuple[str, ...], windows: tuple[Window, ...],
) -> None:
    cutoff = sessions[-1]
    if tuple(data.get("sessions", ())) != sessions or data.get("metadata", {}).get("data_cutoff") != cutoff:
        raise m1.CampaignBlocked("revealed chronology does not match its locked prefix")
    known = set(sessions)
    if (
        not set(data["bars"]["date"]).issubset(known)
        or (data["membership"]["effective_date"] > cutoff).any()
        or any((row.get(key) or "") > cutoff for row in data["identity_map"]
               for key in ("identity_asof", "admitted_start", "admitted_end"))
    ):
        raise m1.CampaignBlocked("future or unregistered rows in revealed input")
    if set(data["bars"].loc[data["bars"]["ticker"] == "SPY", "date"]) != known:
        raise m1.CampaignBlocked("missing SPY session in revealed prefix")
    for window in windows:
        if research_prefix_digest(data, window.sessions[-1]) != window.prefix_sha256:
            raise m1.CampaignBlocked("revealed input changed or does not match its frozen prefix")


def _evaluate(
    data: dict[str, Any], schedule: tuple[PolicyActivation, ...], start: str, end: str, boundary: bool,
) -> dict[str, Any]:
    return {
        scenario.scenario_id: evaluate_policy_schedule(
            data, schedule, start=start, end=end, boundary=boundary, opening_policy=P0, friction_scenario=scenario,
        )
        for scenario in SCENARIOS
    }


def _check_carry(previous: dict[str, Any], current: dict[str, Any], old_end: str, first_day: str) -> None:
    for name, prior in previous.items():
        result = current[name]
        for key in ("fills", "daily_equity", "skipped_entries"):
            if [row for row in result[key] if row["date"] <= old_end] != prior[key]:
                raise m1.CampaignBlocked(f"portfolio history changed at a boundary: {name}/{key}")
        prefix = prior["continuity"]["fill_intents"]
        new = result["continuity"]["fill_intents"]
        if new[:len(prefix)] != prefix:
            raise m1.CampaignBlocked("historical order lineage changed at a boundary")
        pending = {order["intent_id"]: order for orders in prior["pending_intents"].values() for order in orders}
        for fill, intent in zip(result["fills"][len(prefix):], new[len(prefix):], strict=True):
            if fill["date"] == first_day:
                expected = pending.get(intent["intent_id"])
                if expected is None or any(expected.get(key) != val for key, val in intent.items()):
                    raise m1.CampaignBlocked("first next-open fill did not preserve the committed prior order")


def _window_metrics(results: dict[str, Any], window: Window) -> dict[str, Any]:
    first, end = window.sessions[0], window.sessions[-1]
    reduced = {}
    for name, row in results.items():
        if row["status"] != "complete":
            reduced[name] = {"status": "incomplete", "metrics": None}
            continue
        earlier = [mark for mark in row["daily_equity"] if mark["date"] < first]
        opening = earlier[-1]["equity"] if earlier else INITIAL_EQUITY_USD
        start = earlier[-1]["date"] if earlier else first
        daily = [mark for mark in row["daily_equity"] if first <= mark["date"] <= end]
        marks = [mark["equity"] for mark in daily]
        fills = [fill for fill in row["fills"] if first <= fill["date"] <= end]
        trades = [trade for trade in row["metrics"]["closed_trades"] if first <= trade["exit_date"] <= end]
        elapsed = (date.fromisoformat(end) - date.fromisoformat(start)).days
        ratio = marks[-1] / opening
        high = opening
        drawdown = 0.0
        for equity in marks:
            high = max(high, equity)
            drawdown = max(drawdown, 1.0 - equity / high)
        reduced[name] = {
            "status": "complete",
            "metrics": {
                "cagr": ratio ** (365.25 / elapsed) - 1.0 if elapsed else None,
                "max_drawdown": drawdown, "total_return": ratio - 1.0,
                "initial_equity": opening, "final_equity": marks[-1],
                "closed_trade_count": sum(fill["side"] == "SELL" for fill in fills),
            },
            "diagnostics": {
                "buy_fills": sum(fill["side"] == "BUY" for fill in fills),
                "sell_fills": sum(fill["side"] == "SELL" for fill in fills),
                "exit_counts": dict(Counter(trade["exit_reason"] for trade in trades)),
                "skipped_entry_counts": dict(Counter(
                    entry["reason"] for entry in row["skipped_entries"] if first <= entry["date"] <= end
                )),
                "mean_close_exposure": fsum(mark["exposure"] for mark in daily) / len(daily),
                "end_cash_usd": row["continuity"]["cash_cents"] / 100,
                "end_open_positions": len(row["open_positions"]),
                "turnover_over_window_open_equity": fsum(fill["gross_value"] for fill in fills) / opening,
                "friction_usd": fsum(
                    fill[key] for fill in fills
                    for key in ("spread_cost_usd", "market_impact_cost_usd", "commission_usd")
                ),
                "prior_close_spy_regime_sessions": dict(Counter(mark["prior_close_spy_regime"] for mark in daily)),
                "last_evaluated_signal_close_spy_regime": row["continuity"]["prior_close_spy_regime"],
            },
        }
    return reduced


def _probe_metrics(data, schedule, window, start, end, boundary, policy):
    edited = (*schedule[:-1], PolicyActivation(window.sessions[0], policy))
    return _window_metrics(_evaluate(data, edited, start, end, boundary), window)


def _entry_feedback(
    active: PolicyActivation, factual: dict[str, Any], alternative: dict[str, Any],
) -> dict[str, Any]:
    def summary(rows):
        return {
            name: {
                "total_return": row["metrics"]["total_return"],
                "max_window_drawdown": row["metrics"]["max_drawdown"],
                "closed_trades": row["metrics"]["closed_trade_count"],
                "buy_fills": row["diagnostics"]["buy_fills"],
                "mean_close_exposure": row["diagnostics"]["mean_close_exposure"],
            }
            for name, row in rows.items()
        }

    entries_on, entries_off = (factual, alternative) if active.allow_entries else (alternative, factual)
    return {
        "policy_hash": m1.policy_hash(active.policy),
        "factual_entries_enabled": active.allow_entries,
        "entries_on": summary(entries_on),
        "entries_off": summary(entries_off),
    }


def _complete(results: dict[str, Any]) -> bool:
    return all(row["status"] == "complete" for row in results.values())


def _correction_request(request: dict[str, Any], call_id: str, reason: str) -> dict[str, Any]:
    """Ask for a new decision, retaining precisely the already revealed evidence."""
    return m1._context({
        **request,
        "phase": "continuous_commit",
        "probe_slot": None,
        "remaining_probe_attempts": 0,
        "instruction": (
            "The prior commitment failed validation. Return one new commitment using the same evidence "
            "and copy the new context hash. Choose KEEP with the incumbent hash, ADOPT with an eligible "
            "measured hash and its evidence ID, or ABSTAIN with a null hash. No probe is available."
        ),
        "correction": {
            "original_call_id": call_id,
            "original_context_sha256": request["context_sha256"],
            "validation_reason": reason[:_CORRECTION_REASON_CHARS],
        },
    })


def _request(
    phase: str, turn: int, settled: dict[str, Any], history: list[dict[str, Any]],
    incumbent: PolicySpec, probes: list[dict[str, Any]], slot: int | None = None,
    *, incumbent_entries_enabled: bool, agent: dict[str, Any], optional_probes: bool = False,
    recover_commitments: bool = False, composable: bool = False, matched: bool = False,
) -> dict[str, Any]:
    # No plan digest, future calendar, filenames, data/availability counts or
    # results from unrevealed windows ever enter the research worker request.
    cards = {
        m1.policy_hash(incumbent): incumbent.settings(),
        **{p["policy_hash"]: p["policy"] for p in probes if p["status"] == "measured"},
    }
    prior = history[-2:]
    last_probe = next((probe for probe in reversed(probes) if probe["status"] == "measured"), None)
    previous_carry = recover_commitments and settled.get("previous_boundary_disposition") == _NO_VALID_COMMITMENT
    last = last_probe if last_probe is not None else prior[-1] if prior and not previous_carry else None
    feedback = None if last is None else {
        "evidence_id": last["evidence_id"] if last_probe is not None else last["outcome_evidence_id"],
        "hypothesis_outcome": last["hypothesis_outcome"],
    }
    is_probe = phase == "continuous_probe"
    fields = {
        "phase": phase, "experiment_contract": m1.CONTINUOUS_CONTRACT, "turn": turn, "probe_slot": slot,
        "instruction": (
            "Follow this phase and response schema over general researcher notes. Copy supplied hashes exactly. "
            + (
                "Copy a listed measured parent hash and propose exactly one allowed field value different from "
                "that parent's value. Session values are JSON integers; volume_multiplier is a JSON number. "
                "Probe only settled history. An already measured policy is a duplicate, not a new measurement."
                if is_probe else
                "Commit KEEP with the incumbent policy hash, ADOPT with an eligible measured policy hash and its "
                "probe evidence ID, or ABSTAIN with a null policy_hash. KEEP enables incumbent entries; ABSTAIN "
                "disables new entries. Exits and committed next-open orders remain active."
            )
        ),
        "settled_account": settled,
        "diagnostic_scope": (
            "Each base/stress row covers the stated settled window only, including inherited positions. "
            "Fills, exit and skip counts and friction are dated in-window; end cash and positions are carried "
            "as-of close. Probes are retrospective sidecars with entries enabled, not deployed portfolio results. "
            "The last evaluated signal-close SPY regime uses the existing 200-session filter. "
            "Full signal funnel/feature attribution is not recorded; executed and skipped entries are not all opportunities."
        ),
        "prior_decisions": prior,
        "sequential_feedback": feedback,
        "incumbent_entries_enabled": incumbent_entries_enabled,
        "probes": probes,
        "incumbent_policy_hash": m1.policy_hash(incumbent),
        "allowed_parent_policy_hashes": list(cards),
        "measured_policies": cards,
        "hypothesis_contract": {
            **m1.HYPOTHESIS_CONTRACT,
            "test": (
                "Predict the signed change from the cited measured parent to the candidate on the settled window. "
                if is_probe else
                "Predict the signed change next window against continuing the incumbent policy and entry permission. "
            ) + "The change must meet minimum_effect in both cost scenarios.",
            "minimum_effect": (
                "Use a finite positive fraction at most 1 for CAGR/drawdown (0.01 means one percentage point), "
                "or a whole closed_trades count from 1 to 1000."
                + ("" if is_probe else
                   " Use 0 only if both policy and entry permission stay unchanged: KEEP when entries are enabled "
                   "or ABSTAIN when entries are already disabled. This is inconclusive, with no directional grading.")
            ),
            "rationale": (
                "A short, nonblank rationale is enough. Fit the full response within 8 KiB and 2048 output tokens."
            ),
            "feedback": (
                "Cite a nonempty list of unique evidence IDs copied from evidence_ids. When sequential_feedback "
                "exists, include its evidence_id and copy its hypothesis_outcome verdict exactly into prior_verdict; "
                "otherwise use null. Use the prior result as evidence, not as your new prediction."
            ),
        },
        "allowed_changes": {k: list(v) for k, v in m1.STRATEGY_GRAMMAR.items()},
    }

    if matched:
        fields["matched_evidence_bytes"] = cmp.MATCHED_BASE_BYTES
    if composable:
        fields["strategy_space"] = cmp.SPACE
        fields["composable_entry"] = cmp.vocabulary()
        fields["instruction"] += cmp.GRAMMAR_TEXT
    if optional_probes:
        if "matched_entry_feedback" in settled:
            fields["diagnostic_scope"] += (
                " Matched entry feedback replays this settled window from the same starting account and policy, "
                "preserving pending orders and exits; only new entry permission changes. Returns and window "
                "drawdown are fractions. The alternative is retrospective, not portfolio history or a forecast."
            )
        remaining = _MAX_PROBE_ATTEMPTS - len(probes)
        fields["remaining_probe_attempts"] = remaining
        contract = fields["hypothesis_contract"]
        contract["test"] = (
            ("PROBE: candidate minus cited measured parent on the settled window. " if remaining else "")
            + "Commit: chosen policy and entry permission minus continuing the same incumbent next window, "
            "not minus fixed P0. Use CAGR/drawdown fractions (0.01 is one percentage point) or whole "
            "closed-trade counts. A positive signed_effect favors the stated direction, not necessarily "
            "a higher raw metric or a profitable window. The threshold applies in both cost scenarios."
        )
        if remaining:
            fields["instruction"] += (
                " Or choose PROBE: use the normal proposal fields (one allowed field changed from a listed "
                "measured parent), add action PROBE and a short decision_impact stating how the result could "
                "change your choice. Test settled history only. Invalid and duplicate attempts count; "
                "commit now if another test would not inform the decision."
            )
            contract["minimum_effect"] += " PROBE always needs a positive threshold."
        if phase == m1.CONTINUOUS_NATIVE_OPTIONAL_PHASE:
            fields["instruction"] += (
                " Use the required decision object for the action-specific fields "
                "(action plus policy_hash for a commitment, or action, parent_policy_hash, changes and "
                "decision_impact for a probe). Keep context_sha256, evidence_ids and prediction at the top level."
                " Duplicates match the incumbent or a policy already measured in this settled window by policy hash."
                " A measurement from an earlier window is not itself a duplicate here; the same parent and one-field rules apply."
            )

    if recover_commitments:
        # Describe units and the current state, not which decision to make.
        unchanged = "KEEP" if incumbent_entries_enabled else "ABSTAIN"
        fields["hypothesis_contract"]["minimum_effect"] += (
            f" Use an unsigned magnitude; direction is separate. With the current entry permission, "
            f"only {unchanged} leaves both policy and permission unchanged and may use zero."
        )
        if previous_carry:
            fields["hypothesis_contract"]["feedback"] += (
                " The immediately preceding window had no valid model commitment or forecast. "
                "Older decisions are history, not the latest forecast verdict."
            )

    def packet():
        fields["evidence_ids"] = list(dict.fromkeys([
            settled["evidence_id"], *(p["evidence_id"] for p in probes),
            *(key for event in fields["prior_decisions"] for key in (
                event["evidence_id"], event["outcome_evidence_id"],
            )),
        ]))
        return m1._context(fields)

    request = packet()

    def fits():
        candidates = [request]
        if recover_commitments and phase == m1.CONTINUOUS_NATIVE_OPTIONAL_PHASE:
            # Reserve room for a correction without dropping or adding any evidence.
            candidates.append(_correction_request(request, f"window:{turn}:decision:{slot}",
                                                  "x" * _CORRECTION_REASON_CHARS))
        return all(
            (cmp.request_fits(agent, candidate) if composable else cmp.matched_control_fits(agent, candidate) if matched else
             len(m1.canonical_json_bytes({"agent": agent, "request": candidate})) <= m1.MAX_REQUEST_BYTES)
            for candidate in candidates
        )

    # Keep the most recent matched outcome and all current probe evidence. Drop
    # only the optional older decision and shorten long rationale text if needed.
    if not fits() and len(prior) > 1:
        fields["prior_decisions"] = prior[-1:]
        fields["omitted_older_decisions"] = 1
        request = packet()
    if not fits():
        fields = json.loads(m1.canonical_json_bytes(fields))
        for record in (*fields["prior_decisions"], *fields["probes"]):
            prediction = record.get("prediction")
            if prediction is not None and len(prediction["rationale"].encode()) > 256:
                prediction["rationale"] = prediction["rationale"].encode()[:256].decode("utf-8", errors="ignore")
                record["rationale_truncated"] = True
        request = packet()
    if not fits():
        raise m1.CampaignBlocked("required continuous evidence exceeds the frozen 16 KiB limit")
    return request


def _output(result: dict[str, Any]) -> Any:
    return result.get("response") if result.get("status") == "complete" else None


def _choice(raw: object, request: dict[str, Any], probes: list[dict[str, Any]]) -> tuple[str, PolicySpec]:
    keys = set(m1.CONTINUOUS_DECISION_SCHEMA["required"])
    if not isinstance(raw, dict) or set(raw) != keys or raw["context_sha256"] != request["context_sha256"]:
        raise m1.InvalidWorkerOutput("choice must match the exact decision context and schema")
    evidence = raw["evidence_ids"]
    if (
        not isinstance(evidence, list) or not evidence or not all(isinstance(key, str) for key in evidence)
        or len(set(evidence)) != len(evidence) or not set(evidence) <= set(request["evidence_ids"])
    ):
        raise m1.InvalidWorkerOutput("choice cites evidence outside the revealed decision context")
    action, key = raw["action"], raw["policy_hash"]
    incumbent_hash = request["incumbent_policy_hash"]
    incumbent = (cmp.decode(request["measured_policies"][incumbent_hash], incumbent_hash)
                 if request.get("strategy_space") == cmp.SPACE else PolicySpec(**request["measured_policies"][incumbent_hash]))
    chosen = None
    if (action == "KEEP" and key == incumbent_hash) or (action == "ABSTAIN" and key is None):
        chosen = incumbent
    elif action == "ADOPT":
        for probe in probes:
            if probe.get("policy_hash") == key and probe.get("eligible") and probe["evidence_id"] in evidence:
                chosen = (cmp.decode(probe["policy"], key) if request.get("strategy_space") == cmp.SPACE
                          else PolicySpec(**probe["policy"]))
                break
    if chosen is None:
        raise m1.InvalidWorkerOutput("choice is not a keep, abstention, or cited eligible measured policy")
    unchanged = chosen == incumbent and (action != "ABSTAIN") == request["incumbent_entries_enabled"]
    m1._validate_prediction(
        raw["prediction"], request.get("sequential_feedback"), evidence, continuous=True, unchanged=unchanged,
    )
    return action, chosen


def run_replay(
    output: Path, *, warmup: tuple[str, ...], windows: tuple[Window, ...],
    researcher: ResearcherArtifact, approved_plan_sha256: str,
    reveal: Callable[[str], dict[str, Any]], fixture_worker: Callable[..., dict[str, Any]],
    scratch: Path,
) -> dict[str, Any]:
    """Run the locked software exercise. No provider route is available here."""
    plan = plan_replay(warmup, windows, researcher)
    return _run_locked(output, plan, warmup, windows, researcher, approved_plan_sha256, reveal, fixture_worker, scratch)


def run_optional_replay(
    output: Path, *, warmup: tuple[str, ...], windows: tuple[Window, ...],
    researcher: ResearcherArtifact, approved_plan_sha256: str,
    reveal: Callable[[str], dict[str, Any]], fixture_worker: Callable[..., dict[str, Any]],
    scratch: Path,
) -> dict[str, Any]:
    """Exercise optional stopping with a scripted fixture, never a native paid worker."""
    plan = plan_optional_replay(warmup, windows, researcher)
    return _run_locked(output, plan, warmup, windows, researcher, approved_plan_sha256, reveal, fixture_worker, scratch)


def run_composable_replay(
    output: Path, *, warmup, windows, researcher, approved_plan_sha256, reveal, fixture_worker, scratch: Path,
):
    """Offline scripted experiment only, with native-shaped responses and recovery emulation."""
    plan = plan_composable_replay(warmup, windows, researcher)
    return _run_locked(output, plan, warmup, windows, researcher, approved_plan_sha256, reveal, fixture_worker, scratch)


def _optional_proposal(raw: object) -> dict[str, Any]:
    if not isinstance(raw, dict) or raw.get("action") != "PROBE":
        raise m1.InvalidWorkerOutput("choose PROBE or a valid commitment")
    impact = raw.get("decision_impact")
    if not isinstance(impact, str) or not impact.strip():
        raise m1.InvalidWorkerOutput("PROBE must say what its result could change")
    return {key: value for key, value in raw.items() if key not in ("action", "decision_impact")}


def _native_optional_action(raw: object) -> dict[str, Any] | None:
    """Normalize a recognized wire decision for causal validation."""
    branch = raw.get("decision") if isinstance(raw, dict) else None
    action = branch.get("action") if isinstance(branch, dict) else None
    committing = action in ("KEEP", "ADOPT", "ABSTAIN")
    if not committing and action != "PROBE":
        return None
    schema = m1.CONTINUOUS_OPTIONAL_SCHEMA
    fields = schema["properties"]["decision"]["anyOf"][int(committing)]["required"]
    if (
        not isinstance(raw, dict) or set(raw) != set(schema["required"])
        or not isinstance(branch, dict) or set(branch) != set(fields)
    ):
        # A malformed commitment still fails as a commitment, not a second
        # chance to submit it as a probe. Malformed probes spend their slot.
        return {"action": action} if committing else {}
    return {**{key: val for key, val in raw.items() if key != "decision"}, **branch}


def enable_evidence_provenance(plan):
    """Bind a research-only projection to a new native composable plan."""
    if plan.get("mode") != NATIVE_COMPOSABLE_MODE or "evidence_provenance" in plan:
        raise m1.CampaignBlocked("evidence provenance requires a new native composable plan")
    selected = {key: value for key, value in plan.items() if key != "plan_sha256"}
    selected["evidence_provenance"] = ep.SCHEMA
    selected["source_hashes"] = {**plan["source_hashes"],
        "selection/evidence_provenance.py": m1.file_hash(Path(ep.__file__))}
    return {**selected, "plan_sha256": m1.content_hash(selected)}


def _project_provenance(tape, plan, agent, request, call_id):
    if "evidence_provenance" not in plan:
        return request
    # At replay only consumed events qualify. At the verified tail, the journal
    # contains the newly appended causal events that were absent at init.
    prefix = tape.events[:tape.index] if tape.next_kind() is not None else tape.journal.read()
    try:
        projected = ep.project(request, agent, prefix, plan["plan_sha256"])
    except (KeyError, TypeError, ValueError) as exc:
        raise m1.CampaignBlocked("invalid causal evidence provenance") from exc
    candidates = [projected]
    if request["phase"] == m1.CONTINUOUS_NATIVE_OPTIONAL_PHASE:
        candidates.append(_correction_request(projected, call_id, "x" * _CORRECTION_REASON_CHARS))
    if not all(cmp.request_fits(agent, candidate) for candidate in candidates):
        raise m1.CampaignBlocked("typed evidence exceeds locked request or correction allowance")
    return projected


def _run_locked(
    output, plan, warmup, windows, researcher, approved_plan_sha256, reveal, worker, scratch,
    approval=None, before_dispatch=None,
):
    if "evidence_provenance" in plan and (
        plan["evidence_provenance"] != ep.SCHEMA
        or plan.get("mode") != NATIVE_COMPOSABLE_MODE
        or plan.get("source_hashes", {}).get("selection/evidence_provenance.py") != m1.file_hash(Path(ep.__file__))
        or plan.get("source_hashes", {}).get("selection/continuous.py") != m1.file_hash(Path(__file__))
        or m1.content_hash({key: value for key, value in plan.items() if key != "plan_sha256"}) != plan["plan_sha256"]
    ):
        raise m1.CampaignBlocked("evidence provenance does not match the locked research plan")
    if plan.get("mode") in (_OPTIONAL_FIXTURE_MODE, _COMPOSABLE_FIXTURE_MODE) and (approval is not None or before_dispatch is not None):
        raise m1.CampaignBlocked("optional probes are an offline fixture only")
    if plan.get("mode") in (_COMPOSABLE_FIXTURE_MODE, NATIVE_COMPOSABLE_MODE) and (
        plan.get("strategy_space") != cmp.SPACE or plan.get("commitment_recovery") != RECOVERY_POLICY
    ):
        raise m1.CampaignBlocked("invalid composable plan")
    if plan.get("mode") not in (_COMPOSABLE_FIXTURE_MODE, NATIVE_COMPOSABLE_MODE) and "strategy_space" in plan:
        raise m1.CampaignBlocked("composable marker on legacy plan")
    if plan.get("mode") == NATIVE_COMPOSABLE_MODE and plan.get("grammar_request_bytes") != cmp.EXTRA_GRAMMAR_BYTES:
        raise m1.CampaignBlocked("missing locked composable grammar limit")
    matched = plan.get("mode") in (NATIVE_MATCHED_CONTROL_MODE, NATIVE_COMPOSABLE_MODE)
    if matched != ("matched_evidence_bytes" in plan) or (matched and plan["matched_evidence_bytes"] != cmp.MATCHED_BASE_BYTES):
        raise m1.CampaignBlocked("invalid matched evidence allowance")
    if plan.get("mode") in (NATIVE_OPTIONAL_MODE, NATIVE_RECOVERY_MODE, NATIVE_MATCHED_CONTROL_MODE, NATIVE_COMPOSABLE_MODE) and (
        approval is None or plan.get("approval") != approval or before_dispatch is None
    ):
        raise m1.CampaignBlocked("native optional replay requires its locked approval and preflight")
    if plan.get("mode") in (NATIVE_RECOVERY_MODE, NATIVE_MATCHED_CONTROL_MODE, NATIVE_COMPOSABLE_MODE) and plan.get("commitment_recovery") != RECOVERY_POLICY:
        raise m1.CampaignBlocked("native recovery requires the locked correction and fallback policy")
    if approved_plan_sha256 != plan["plan_sha256"]:
        raise m1.CampaignBlocked("continuous replay plan differs from the approved digest")
    agent = researcher.agent
    output = Path(output) if approval is not None else Path(output).resolve()
    scratch = Path(scratch).resolve()
    if not scratch.is_dir() or scratch.is_relative_to(output) or output.is_relative_to(scratch):
        raise ValueError("use an existing, separate disposable scratch directory")
    def replay(journal, identity, mark_paid_intent=None):
        tape = _Tape(journal, approval, before_dispatch, mark_paid_intent, plan.get("strategy_space"), plan.get("matched_evidence_bytes"))
        observed = tape.consume("campaign_started")
        if (
            observed.get("schema_version") != 1
            or m1.canonical_json_bytes(observed.get("identity")) != m1.canonical_json_bytes(identity)
        ):
            raise m1.CampaignBlocked("continuous journal identity differs from the locked plan")
        return _run(tape, plan, windows, warmup, agent, reveal, worker, scratch)

    if approval is not None:
        with _paid_journal(output, plan) as (journal, identity, mark_paid_intent):
            return replay(journal, identity, mark_paid_intent)

    with m1.campaign_lock(output):
        journal = m1.CampaignJournal(output, create_identity=plan if not (output / "events.sqlite3").is_file() else None)
        return replay(journal, plan)


def _choose_with_recovery(
    tape, plan, index, used, call_id, request, result, raw, probes, agent, worker, scratch,
):
    """Resolve a settled rejection without accepting it or revealing more data."""
    limit = plan["max_dispatches"]
    corrected = False
    while True:
        try:
            action, chosen = _choice(raw, request, probes)
        except m1.InvalidWorkerOutput as exc:
            wire = _output(result)
            if (
                not isinstance(wire, dict) or wire.get("context_sha256") != request["context_sha256"]
                or not isinstance(raw, dict) or raw.get("action") not in ("KEEP", "ADOPT", "ABSTAIN")
            ):
                # Only a recognized commitment to this context can be repaired
                # or carried, including on forced and corrective responses.
                tape.record("continuous_blocked_choice", {"window": index, "reason": str(exc)})
                raise m1.CampaignBlocked("invalid continuous choice; further revelation is blocked") from exc
            tape.record("continuous_rejected_commitment", {
                "window": index, "call_id": call_id, "context_sha256": request["context_sha256"],
                "result_sha256": m1.content_hash(result), "reason": str(exc),
            })
            if corrected or used >= RECOVERY_POLICY["max_calls_per_decision"] or tape.dispatches >= limit:
                disposition = "correction_rejected" if corrected else "no_correction_slot"
                return None, None, call_id, raw, disposition
            request = _correction_request(request, call_id, str(exc))
            call_id = f"window:{index}:correction"
            result = tape.dispatch(call_id, request, agent, worker, limit, scratch)
            raw = _output(result)
            corrected = True
        else:
            return action, chosen, call_id, raw, "corrected" if corrected else "first_pass"


def _run(tape, plan, windows, sessions, agent, reveal, worker, scratch):
    composable = plan["mode"] in (_COMPOSABLE_FIXTURE_MODE, NATIVE_COMPOSABLE_MODE)
    matched = plan["mode"] in (NATIVE_MATCHED_CONTROL_MODE, NATIVE_COMPOSABLE_MODE)
    recovery = plan["mode"] == NATIVE_RECOVERY_MODE or composable or matched
    native_optional = recovery or plan["mode"] == NATIVE_OPTIONAL_MODE
    optional = native_optional or plan["mode"] == _OPTIONAL_FIXTURE_MODE
    start = windows[0].sessions[0]
    schedule = (PolicyActivation(start, P0),)
    control_schedule = schedule
    previous = None
    actions = []
    history = []
    receipts = []
    prior_schedule = schedule
    prior_committed = None
    carries = []
    for index, window in enumerate(windows):
        end = window.sessions[-1]
        intermediate = index + 1 < len(windows)
        sessions += window.sessions
        data = reveal(end)
        try:
            _prefix(data, sessions, windows[:index + 1])
        except (AttributeError, KeyError, TypeError, ValueError) as exc:
            raise m1.CampaignBlocked("invalid revealed input schema or cutoff") from exc
        results = _evaluate(data, schedule, start, end, intermediate)
        control = _evaluate(data, control_schedule, start, end, intermediate)
        if not _complete(results) or not _complete(control):
            tape.record("continuous_incomplete", {
                "window": index, "account_sha256": m1.content_hash(results), "p0_sha256": m1.content_hash(control),
            })
            raise m1.CampaignBlocked("incomplete continuous account or fixed-P0 valuation")
        if previous is not None:
            _check_carry(previous, results, windows[index - 1].sessions[-1], window.sessions[0])
        measured, baseline = _window_metrics(results, window), _window_metrics(control, window)
        feedback = entry_alternative = None
        active = schedule[-1]
        if optional and (index > 0 if recovery else bool(actions)):
            alternate_schedule = (
                *schedule[:-1], PolicyActivation(active.session, active.policy, allow_entries=not active.allow_entries),
            )
            alternate = _evaluate(data, alternate_schedule, start, end, intermediate)
            if not _complete(alternate):
                tape.record("continuous_incomplete", {
                    "window": index, "reason": "matched_entry_alternative_incomplete",
                    "account_sha256": m1.content_hash(results),
                    "alternate_account_sha256": m1.content_hash(alternate),
                })
                raise m1.CampaignBlocked("incomplete matched entry alternative")
            _check_carry(previous, alternate, windows[index - 1].sessions[-1], window.sessions[0])
            entry_alternative = _window_metrics(alternate, window)
        settled_commitment = prior_committed if recovery else actions[-1] if actions else None
        if settled_commitment is not None:
            prior = prior_schedule[-1]
            if active.policy == prior.policy and active.allow_entries == prior.allow_entries:
                # An unchanged action has no distinct counterfactual. Keep the
                # account measurements without grading its directional forecast against itself.
                feedback = {"verdict": "inconclusive", "signed_effects": {}, "reason": "unchanged_action"}
            else:
                # When only entry permission changed, toggling it back is
                # equivalent to simply continuing the prior activation.
                incumbent_metrics = (
                    entry_alternative if entry_alternative is not None and active.policy == prior.policy else
                    _window_metrics(_evaluate(data, prior_schedule, start, end, intermediate), window)
                )
                prediction = settled_commitment["choice"]["prediction"]
                feedback = m1._hypothesis_outcome(
                    {"response": {"prediction": prediction}}, research_utility(incumbent_metrics, measured),
                )
        settled = {
            "evidence_id": f"window:{index}:settled", "start": window.sessions[0], "end": end,
            "portfolio": measured, "fixed_p0": baseline, "previous_prediction_outcome": feedback,
        }
        if recovery and index:
            settled["previous_boundary_disposition"] = (
                "MODEL_COMMITMENT" if settled_commitment is not None else _NO_VALID_COMMITMENT
            )
        if entry_alternative is not None:
            settled["matched_entry_feedback"] = _entry_feedback(active, measured, entry_alternative)
        receipt = {
            **settled, "input_prefix_sha256": window.prefix_sha256,
            "account_sha256": m1.content_hash(results), "p0_sha256": m1.content_hash(control),
        }
        if (composable or matched) and index:
            if entry_alternative is None:
                raise m1.CampaignBlocked("missing assessor entry toggle")
            assessor_continue = _evaluate(data, prior_schedule, start, end, intermediate)
            if not _complete(assessor_continue):
                raise m1.CampaignBlocked("incomplete assessor continuation")
            _check_carry(previous, assessor_continue, windows[index - 1].sessions[-1], window.sessions[0])
            outcomes = {"candidate": results, "continue": assessor_continue, "entry_toggle": alternate}
            tape.record("composable_assessor_receipt", {
                "window": index, "start": window.sessions[0], "end": end, "input_prefix_sha256": window.prefix_sha256,
                "opening_account_sha256": {s: m1.content_hash(previous[s]) for s in previous},
                "opening_pending_sha256": {s: m1.content_hash(previous[s]["pending_intents"]) for s in previous},
                "candidate_policy_hash": m1.policy_hash(active.policy),
                "incumbent_policy_hash": m1.policy_hash(prior_schedule[-1].policy),
                "candidate_entries_enabled": active.allow_entries,
                "incumbent_entries_enabled": prior_schedule[-1].allow_entries,
                "decision_sha256": None if settled_commitment is None else m1.content_hash(settled_commitment),
                "outcomes": {role: {"scenario_account_sha256": {s: m1.content_hash(v) for s, v in outcome.items()},
                                    "metrics": _window_metrics(outcome, window)} for role, outcome in outcomes.items()},
            })
        tape.record("continuous_settled", receipt)
        if settled_commitment is not None:
            committed = settled_commitment
            history.append({
                "evidence_id": committed["evidence_id"], "as_of": committed["as_of"],
                "action": committed["choice"]["action"], "policy": committed["policy"],
                "prediction": committed["choice"]["prediction"],
                "decision_evidence_ids": committed["choice"]["evidence_ids"],
                "outcome_evidence_id": settled["evidence_id"], "outcome_end": end,
                "hypothesis_outcome": feedback,
            })
        receipts.append(receipt)
        previous = results
        if not intermediate:
            break

        incumbent = schedule[-1].policy
        probes = []
        seen = {m1.policy_hash(incumbent)}
        probe_phase = m1.CONTINUOUS_NATIVE_OPTIONAL_PHASE if native_optional else (
            "continuous_optional" if optional else "continuous_probe"
        )
        for slot in range(1, _MAX_PROBE_ATTEMPTS + 1):
            evidence_id = f"window:{index}:probe:{slot}"
            request = _request(
                probe_phase,
                index, settled, history, incumbent, probes, slot,
                incumbent_entries_enabled=schedule[-1].allow_entries, agent=agent, optional_probes=optional,
                recover_commitments=recovery, composable=composable, matched=matched,
            )
            used = slot
            call_id = f"window:{index}:decision:{slot}" if optional else evidence_id
            request = _project_provenance(tape, plan, agent, request, call_id)
            result = tape.dispatch(call_id, request, agent, worker, plan["max_dispatches"], scratch)
            raw = _output(result)
            if recovery and (not isinstance(raw, dict) or raw.get("context_sha256") != request["context_sha256"]):
                tape.record("continuous_blocked_choice", {
                    "window": index, "reason": "response does not match the exact decision context",
                })
                raise m1.CampaignBlocked("invalid continuous choice; further revelation is blocked")
            if optional:
                if native_optional:
                    raw = _native_optional_action(raw)
                    if raw is None:
                        # An unrecognized wire action is not permission to probe again.
                        break
                if isinstance(raw, dict) and raw.get("action") in ("KEEP", "ADOPT", "ABSTAIN"):
                    break
                try:
                    raw = _optional_proposal(raw)
                except m1.InvalidWorkerOutput as exc:
                    probe = {"evidence_id": evidence_id, "status": "invalid", "reason": str(exc)}
                    tape.record("continuous_probe", probe)
                    probes.append(probe)
                    continue
            parents = {key: (cmp.decode(policy, key) if composable else PolicySpec(**policy))
                       for key, policy in request["measured_policies"].items()}
            parent, candidate, reason = (cmp.resolve(raw, request, parents) if composable
                                         else m1._resolve_sequential_action(raw, request, parents))
            probe = {"evidence_id": evidence_id, "status": "invalid", "reason": reason}
            if candidate is not None:
                key = m1.policy_hash(candidate)
                if key in seen:
                    probe.update(status="duplicate", reason="policy already measured", policy_hash=key)
                else:
                    seen.add(key)
                    args = (data, schedule, window, start, end, intermediate)
                    # Both sidecars enable entries; the settled account may have abstained.
                    if parent == incumbent and active.allow_entries:
                        parent_metrics = measured
                    elif parent == incumbent and entry_alternative is not None:
                        parent_metrics = entry_alternative
                    else:
                        parent_metrics = _probe_metrics(*args, parent)
                    candidate_metrics = _probe_metrics(*args, candidate)
                    score = research_utility(baseline, candidate_metrics)
                    field = next(iter(raw["changes"]))
                    probe = {
                        "evidence_id": evidence_id, "status": "measured", "policy_hash": key,
                        "parent_policy_hash": m1.policy_hash(parent), "policy": candidate.settings(),
                        "reason": score["reason"], "metrics": candidate_metrics,
                        "change": {"field": field,
                                   "from": parent.settings().get(field) if composable else parent.settings()[field],
                                   "to": candidate.settings().get(field) if composable else candidate.settings()[field]},
                        "prediction": raw["prediction"],
                        "eligible": score["reason"] == "eligible",
                        "hypothesis_outcome": m1._hypothesis_outcome(
                            {"response": raw}, research_utility(parent_metrics, candidate_metrics),
                        ),
                    }
            tape.record("continuous_probe", probe)
            probes.append(probe)

        else:
            request = _request(
                "continuous_commit", index, settled, history, incumbent, probes,
                incumbent_entries_enabled=schedule[-1].allow_entries, agent=agent, optional_probes=optional,
                recover_commitments=recovery, composable=composable, matched=matched,
            )
            used = _MAX_PROBE_ATTEMPTS + 1
            call_id = f"window:{index}:choice"
            request = _project_provenance(tape, plan, agent, request, call_id)
            result = tape.dispatch(call_id, request, agent, worker, plan["max_dispatches"], scratch)
            raw = _output(result)
        activation = windows[index + 1].sessions[0]
        if recovery:
            action, chosen, call_id, raw, disposition = _choose_with_recovery(
                tape, plan, index, used, call_id, request, result, raw, probes, agent, worker, scratch,
            )
            if action is None:
                carry = {
                    "window": index, "as_of": end, "activation": activation,
                    "disposition": _NO_VALID_COMMITMENT, "reason": disposition,
                    "last_rejected_call_id": call_id, "policy": incumbent.settings(),
                    "entries_enabled": active.allow_entries,
                    "after_settlement_sha256": m1.content_hash(receipt),
                }
                tape.record("continuous_carried_forward", carry)
                carries.append(carry)
                prior_committed = None
                prior_schedule = schedule
                schedule += (PolicyActivation(activation, incumbent, allow_entries=active.allow_entries),)
                continue
        else:
            try:
                action, chosen = _choice(raw, request, probes)
            except m1.InvalidWorkerOutput as exc:
                tape.record("continuous_blocked_choice", {"window": index, "reason": str(exc)})
                raise m1.CampaignBlocked("invalid continuous choice; further revelation is blocked") from exc
        record = {
            "evidence_id": f"window:{index}:committed", "as_of": end,
            "activation": activation, "choice": raw, "policy": chosen.settings(),
            "after_settlement_sha256": m1.content_hash(receipt),
        }
        if recovery:
            record.update(call_id=call_id, disposition=disposition)
        tape.record("continuous_committed", record)
        actions.append(record)
        prior_committed = record
        prior_schedule = schedule
        schedule += (PolicyActivation(record["activation"], chosen, allow_entries=action != "ABSTAIN"),)

    terminal = {
        "status": "complete", "plan_sha256": plan["plan_sha256"], "settlement_sha256": m1.content_hash(receipts),
        "commitments_sha256": m1.content_hash(actions), "account_sha256": m1.content_hash(results),
        "fixed_p0_sha256": m1.content_hash(control),
    }
    if tape.approval is not None:
        terminal["route_evidence"] = {
            "catalog_attested_snapshot": tape.approval["model_snapshot"],
            "dated_response_model_count": tape.dated_responses,
            "alias_response_model_count": tape.dispatches - tape.dated_responses,
        }
        terminal["metering"] = {
            "settled_dispatches": tape.dispatches, "provider_cost_usd": str(tape.cost),
            "input_plus_output_tokens": tape.tokens,
        }
    if recovery:
        terminal.update(
            carry_forwards_sha256=m1.content_hash(carries),
            decision_coverage={
                "first_pass": sum(row["disposition"] == "first_pass" for row in actions),
                "corrected": sum(row["disposition"] == "corrected" for row in actions),
                "no_valid_commitment": len(carries),
            },
        )
    tape.record("continuous_completed", terminal)
    if tape.next_kind() is not None:
        raise m1.CampaignBlocked("extra event after the verified campaign")
    return {
        **terminal, "settlements": receipts, "commitments": actions, "account": results, "fixed_p0": control,
        **({"carry_forwards": carries} if recovery else {}),
    }
