"""Test native launch contract and module-owned fixture with no transport I/O."""
from __future__ import annotations

from decimal import Decimal
from functools import wraps
from pathlib import Path


import pytest

from core import price_volume_agents as m1
from core import price_volume_model as model
from core.selection import continuous as c
from scripts.paired_feedback_ablation import Blocked
from scripts import paired_feedback_loop as paired
from scripts import paired_feedback_mock_transport as native
from tests.test_paired_feedback_ablation import synthetic as synthetic
from tests.test_paired_feedback_loop import AGENT, APPROVAL, prepared as prepared


@pytest.fixture(autouse=True)
def no_native_functions(monkeypatch):
    def forbidden(*_args, **_kwargs):
        pytest.fail("native provider boundary invoked")

    for name in ("prepare_native_openrouter", "invoke_openrouter", "_openrouter_key"):
        monkeypatch.setattr(model, name, forbidden)


@pytest.fixture
def locked(prepared, tmp_path):
    states, _, _, _ = prepared
    output, scratch = tmp_path / "run", tmp_path / "scratch"
    scratch.mkdir()
    return output, scratch, states, AGENT, paired.ceiling(APPROVAL)


def digest(args, episodes, *, fixture_case="normal"):
    return native.mock_plan(*args, episodes=episodes, fixture_case=fixture_case)["plan_sha256"]


def test_launch_gate_rejects_decorated_transport_before_any_invocation(locked):
    invoked = []

    @wraps(model.prepare_native_openrouter)
    def decorated_prepare(*args, **kwargs):
        invoked.append("prepare")
        return model.prepare_native_openrouter(*args, **kwargs)

    @wraps(model.invoke_openrouter)
    def decorated_invoke(*args, **kwargs):
        invoked.append("invoke")
        return model.invoke_openrouter(*args, **kwargs)

    with pytest.raises(m1.CampaignBlocked, match="provider path disabled"):
        native.launch_provider("exact-looking-approval", "claimed execution host")
    with pytest.raises(TypeError, match="unexpected keyword argument"):
        native.run_mock(*locked, digest(locked, 1), episodes=1,
                        prepare=decorated_prepare, invoke=decorated_invoke)
    with pytest.raises(Blocked, match="unknown offline fixture case"):
        native.run_mock(*locked, digest(locked, 1), episodes=1, fixture_case=decorated_prepare)
    assert not invoked and not locked[0].exists()


def test_exact_digest_binds_output_fault_budget_and_no_unapproved_write(locked):
    with pytest.raises(Blocked, match="exact mock plan approval"):
        native.run_mock(*locked, "0" * 64, episodes=2)
    with pytest.raises(Blocked, match="exact mock plan approval"):
        native.run_mock(*locked, digest(locked, 1), episodes=2)
    with pytest.raises(Blocked, match="exact mock plan approval"):
        native.run_mock(*locked, digest(locked, 2), episodes=2, fixture_case="unknown")
    plan = native.mock_plan(*locked, episodes=2)
    assert plan["approval"]["total_usd"] == "1.296"
    assert plan["approval"]["total_tokens"] == 1_188_000
    assert plan["approval"]["total_worker_seconds"] == 2160
    assert model.budget_reservation(plan["approval"], 107)["cost_upper_bound_usd"] == "0.012"
    with pytest.raises(m1.CampaignBlocked, match="cannot reserve"):
        model.budget_reservation(plan["approval"], 108)
    assert not locked[0].exists()


@pytest.mark.parametrize("reason", ["bad_price", "wrong_route"])
def test_catalog_preflight_fails_before_intent(locked, reason):
    with pytest.raises(ValueError, match="price exceeds its reservation|pinned model snapshot"):
        native.run_mock(*locked, digest(locked, 2, fixture_case=reason), episodes=2, fixture_case=reason)
    journal = m1.CampaignJournal(locked[0])
    assert not journal.read("reserved") and not journal.read("dispatch_intent")
    assert len((Path(c.paid_execution(locked[0])["claim"]) / "once.jsonl").read_bytes().splitlines()) == 1


def test_full_positive_seal_independent_audit_and_zero_redispatch(locked):
    approved = digest(locked, 36)
    seal = native.run_mock(*locked, approved)
    assert seal["provider_calls"] == 0 and seal["simulated_calls"] == 36
    assert seal["all_registered_episodes"] is True
    assert seal["metering"]["total"] == {
        "settled_calls": 36, "input_tokens": 32400, "output_tokens": 7200,
        "cached_input_tokens": 360, "provider_cost_usd": "0.072",
    }
    for arm in ("A", "B"):
        rows = seal["metering"]["by_arm"][arm]
        assert rows["settled_calls"] == 18 and Decimal(rows["provider_cost_usd"]) == Decimal("0.036")
    journal = m1.CampaignJournal(locked[0])
    rows = journal.read()
    assert len(journal.read("reserved")) == len(journal.read("dispatch_intent")) == len(journal.read(
        "worker_settled")) == 36
    assert rows[-1]["payload"]["journal_prefix_sha256"] == m1.content_hash(rows[:-1])
    assert len(rows[-1]["payload"]["commitments_sha256"]) == 64
    assert native.audit_mock(*locked, approved) == seal
    assert native.run_mock(*locked, approved) == seal
    assert journal.read() == rows


def test_unknown_dispatch_never_retried_or_sealed(locked):
    case = "unknown"
    approved = digest(locked, 1, fixture_case=case)
    with pytest.raises(KeyboardInterrupt):
        native.run_mock(*locked, approved, episodes=1, fixture_case=case)
    with pytest.raises(m1.UncertainDispatch, match="never redispatch automatically"):
        native.run_mock(*locked, approved, episodes=1, fixture_case=case)
    with pytest.raises(Blocked, match="complete unique original seal"):
        native.audit_mock(*locked, approved, episodes=1, fixture_case=case)
    journal = m1.CampaignJournal(locked[0])
    assert len(journal.read("dispatch_intent")) == 1 and not journal.read("paired_dispatch_sealed")


@pytest.mark.parametrize("failure", ["unmetered", "duplicate", "broken"])
def test_receipt_failure_stops_and_never_retries(locked, failure):
    approved = digest(locked, 3, fixture_case=failure)
    with pytest.raises(m1.CampaignBlocked, match="usage is unknown|duplicate native provider|worker failed"):
        native.run_mock(*locked, approved, episodes=3, fixture_case=failure)
    with pytest.raises(m1.CampaignBlocked):
        native.run_mock(*locked, approved, episodes=3, fixture_case=failure)
    journal = m1.CampaignJournal(locked[0])
    assert len(journal.read("dispatch_intent")) == (2 if failure == "duplicate" else 1)
    assert not journal.read("paired_dispatch_sealed")
    assert "exception text" not in str(journal.read())


def test_prepared_arm_cannot_deliver_different_context(locked):
    budget = locked[-1]
    plan = native.mock_plan(*locked, episodes=1)
    ep = paired.locked_order()[0]
    state = locked[2][ep.window]
    full = state.packet(m1.CONTINUOUS_NATIVE_OPTIONAL_PHASE, [], 1, AGENT, paired.FULL)
    masked = paired.mask_packet(full, AGENT, paired.MASK)
    boundary = native._FixtureBoundary(plan, "normal")
    boundary.preflight("opaque-test-slot", AGENT, full)
    with pytest.raises(m1.CampaignBlocked, match="paired adapter worker failed"):
        boundary.worker(AGENT, masked, runtime={
            "native_call_id": "opaque-test-slot", "approval": budget, "model": budget["model"],
            "reasoning_effort": "medium",
        }, worker_dir=locked[1])
    assert not locked[0].exists()


def test_audit_refuses_mutated_schema_even_when_receipts_parse(locked):
    approved = digest(locked, 1)
    native.run_mock(*locked, approved, episodes=1)
    journal = m1.CampaignJournal(locked[0])
    with journal.connect() as db:
        db.execute("DROP TRIGGER events_no_update")
    with pytest.raises(Blocked, match="append-only journal schema differs"):
        native.audit_mock(*locked, approved, episodes=1)
