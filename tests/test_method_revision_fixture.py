"""Actual recurrent coordinator/inner path, synthetic native-shaped fixture only."""

import json
import sqlite3
import hashlib
from collections import Counter
from unittest.mock import patch
import httpx
import pytest
from core.method_revision_fixture import build, MODE
from core.recurrent_stage import H, m, t, CAPS
from core.researcher_method_contract import J
from scripts.recurrent_method_fixture import MethodRun
from scripts.recurrent_dev import TASKS, R0
from tests.test_recurrent_stage import world, old
from scripts import continuous_research_replay as n

NEW1 = "Compare paired drawdown signs before interpreting evidence."
NEW2 = "Check competing hypothesis signs against the same reference."


class Fixture:
    def __init__(self, mode):
        self.mode = mode
        self.calls = 0
        self.wires = {}
        self.audits = []

    def review(self, packet, proposal, target):
        self.audits.append((packet["task"], target.copy()))
        reject = self.mode == "skip"
        return {
            **target,
            "verdict": "reject" if reject else "method_only",
            "reason": "fixed_trading_action" if reject else None,
        }

    def handler(self, req):
        if req.method == "GET":
            route = dict(
                tag="kt/mxfp4",
                name="KT | " + n.APPROVAL["model_snapshot"],
                provider_name="KT",
                supported_parameters=["max_tokens", "response_format", "structured_outputs", "reasoning"],
                context_length=1048576,
                max_completion_tokens=2048,
                pricing={"prompt": "0.00000035", "completion": "0.000009"},
            )
            return httpx.Response(200, json={"data": dict(id=n.APPROVAL["model"], endpoints=[route])})
        self.calls += 1
        msg = json.loads(req.content)
        obj = json.loads(msg["messages"][1]["content"])
        q, a = obj["request"], obj["agent"]
        if q["phase"] == "self_revision":
            g = q["generation"]
            assert q["mode"] == MODE
            packet = q["evidence_packet"] | {"method": {k: a[k] for k in ("instruction", "research_notes")}}
            req2, schema, wire = build(a, packet)
            assert q == req2 and req.content == wire
            assert msg["response_format"]["json_schema"]["schema"] == schema
            assert H(packet) == q["packet_sha256"]
            assert packet["task"] == f"D{g}"
            assert "method_candidate_offline" not in json.dumps(packet)
            assert all(x["evidence_id"].startswith(f"D{g}:") for x in packet["development_memory"])
            assert "no qualification outcomes" in packet["immutable_protocol"]["rules"]["chronology"]
            self.wires[f"D{g}-revision"] = hashlib.sha256(req.content).hexdigest()
            raw = dict(
                outcome="PROPOSE",
                packet_sha256=H(packet),
                parent_sha256=H(a),
                edits=[
                    dict(
                        field="research_notes",
                        before=a["research_notes"],
                        after=a["research_notes"] + "\n" + (NEW1 if g == 1 else NEW2),
                    )
                ],
                evidence_ids=[packet["development_memory"][0]["evidence_id"]],
                rationale="Mock audit; historical observations belong here only.",
                expected_observable_difference="Compare explicitly against a reference.",
            )
            if self.mode == "skip" and g == 1:
                raw["edits"][0]["after"] += "Always hold the position."
            elif self.mode == "skip" and g == 2:
                raw.update(outcome="NO_CHANGE", edits=[], evidence_ids=[], expected_observable_difference="")
        else:
            raw = old.scripted(old.ROOT.agent, q)["response"]
            if q["settled_account"]["end"][:4] in ("2010", "2014"):
                pass
            elif q["turn"]:
                raw["decision"] = dict(action="ABSTAIN", policy_hash=None)
                raw["prediction"]["direction"] = "decrease"
            elif not q["probes"]:
                raw["decision"] = dict(
                    action="PROBE",
                    parent_policy_hash=q["incumbent_policy_hash"],
                    changes={
                        "volume_multiplier": 1.25
                        if NEW1 in a["research_notes"] and NEW2 not in a["research_notes"]
                        else 1.75
                    },
                    decision_impact="Test eligibility.",
                )
            else:
                probe = q["probes"][0]
                assert probe["eligible"]
                raw["decision"] = dict(action="ADOPT", policy_hash=probe["policy_hash"])
        payload = dict(
            id=f"method-mock-{self.calls}",
            model=n.APPROVAL["model" if self.calls % 2 else "model_snapshot"],
            provider="KT",
            usage=dict(prompt_tokens=100, completion_tokens=100, cost=0.000935),
            choices=[dict(finish_reason="stop", message=dict(content=json.dumps(raw)))],
        )
        return httpx.Response(200, json=payload)


def run(root, mode):
    worlds = {k: world(i) for i, k in enumerate(TASKS)}
    f = Fixture(mode)
    r = MethodRun(
        {k: v[:2] for k, v in worlds.items()},
        {k: v[2] for k, v in worlds.items()},
        root,
        handler=f.handler,
        reviewer=f.review,
    )
    with patch.object(t, "_openrouter_key", side_effect=AssertionError("no credentials in fixture")) as key:
        summary = r.run()
        key.assert_not_called()
    with sqlite3.connect(root / "global.sqlite3") as db:
        rows = db.execute("select stage,call,wire,receipt,cost from calls").fetchall()
    assert len(rows) == f.calls == summary["calls"] <= 50
    assert all(count <= CAPS[stage] for stage, count in Counter(row[0] for row in rows).items())
    assert t.Decimal(summary["cost"]) <= t.Decimal("19.27168")
    assert all(w and rc and cost is not None for _, _, w, rc, cost in rows)
    for stage, w in f.wires.items():
        (row,) = [row for row in rows if row[0] == stage]
        assert row[2] == w
        plan = J((root / (stage + ".json")).read_bytes())
        assert plan["wire"] == w and plan["mock_only"] is True
        (intent,) = m.CampaignJournal(root / stage).read("dispatch_intent")
        assert H(intent["payload"]["request"]) == plan["request"]
        assert sum(x[0] == stage for x in rows) == 1
    assert J((root / "root.json").read_bytes())["mode"] == MODE
    return r, summary, f


def _report(root, task, role):
    return J((root / f"{task}-{role}" / "report.json").read_bytes())


def test_two_cycle_method_recurrence_native_fixture(tmp_path):
    root = tmp_path / "root"
    r, s, f = run(root, "normal")
    assert [x["decision"] for x in s["gates"]] == ["accept", "retain"]
    assert s["audit"]
    assert r.active.sha256 != R0.sha256
    assert NEW1 in r.active.agent["research_notes"] and NEW2 not in r.active.agent["research_notes"]
    assert r.active.agent["evidence_ids"] == []
    assert r.active.agent["rationale"] == "Method-only fixture; audit retained separately."
    q1p, q1c = _report(root, "Q1", "parent"), _report(root, "Q1", "challenger")
    q2p, q2c = _report(root, "Q2", "parent"), _report(root, "Q2", "challenger")
    assert q1c["metrics"]["base"]["total_return"] < q1p["metrics"]["base"]["total_return"]
    assert q2c["metrics"]["base"]["total_return"] > q2p["metrics"]["base"]["total_return"]
    assert _report(root, "D2", "active")["parent"] == r.active.sha256
    assert _report(root, "Q3", "original")["parent"] == R0.sha256
    assert _report(root, "Q3", "retained")["parent"] == r.active.sha256
    assert [task for task, _ in f.audits] == ["D1", "D2"]
    for task in ("D1", "D2"):
        audit = J((root / f"{task}-revision" / "method-audit.json").read_bytes())
        assert audit["mock_only"] is True and audit["audit"]["proposal"]["rationale"].startswith("Mock audit")
        assert audit["audit"]["synthetic_review_only"]["verdict"] == "method_only"
    print(
        "Fixture gate outcomes",
        s["gates"][0]["decision"],
        s["gates"][1]["decision"],
        "base returns",
        q1p["metrics"]["base"]["total_return"],
        q1c["metrics"]["base"]["total_return"],
        q2p["metrics"]["base"]["total_return"],
        q2c["metrics"]["base"]["total_return"],
    )


def test_scope_rejection_and_no_change_skip_qualification(tmp_path):
    root = tmp_path / "root"
    r, s, f = run(root, "skip")
    assert [x["decision"] for x in s["gates"]] == ["skip", "skip"]
    assert not s["audit"] and r.active.contents == R0.contents
    assert not any(x.name.startswith("Q") and x.is_dir() for x in root.iterdir())
    assert (
        J((root / "D1-revision" / "method-audit.json").read_bytes())["audit"]["assessment"]["disposition"]
        == "semantic_fixed_trading_action"
    )
    assert (
        J((root / "D2-revision" / "method-audit.json").read_bytes())["audit"]["assessment"]["disposition"]
        == "no_change"
    )
    assert [task for task, _ in f.audits] == ["D1"]


def test_no_authority(tmp_path):
    with pytest.raises(m.CampaignBlocked):
        MethodRun({}, {}, tmp_path / "root")


def test_nonmeasured_probe_whitelist():
    from core.researcher_method_contract import bind_probe_receipt, Block

    parent = {"breakout_sessions": 20, "exit_sessions": 10, "volume_multiplier": 1.5}
    parent_hash = H(parent)
    request = dict(
        context_sha256="a",
        turn=0,
        probe_slot=1,
        allowed_parent_policy_hashes=[parent_hash],
        measured_policies={parent_hash: parent},
    )
    response = dict(
        context_sha256="a",
        decision=dict(action="PROBE", parent_policy_hash=parent_hash, changes={"breakout_sessions": 30}),
    )
    invalid = dict(evidence_id="window:0:probe:1", status="invalid", reason="outside contract")
    bind_probe_receipt(request, response, invalid)
    with pytest.raises(Block, match="nonmeasured receipt shape"):
        bind_probe_receipt(request, response, invalid | {"policy_hash": "fake"})
    with pytest.raises(Block, match="nonmeasured receipt shape"):
        bind_probe_receipt(request, response, invalid | {"reason": ""})
    duplicate = invalid | {
        "status": "duplicate",
        "reason": "already measured",
        "policy_hash": H(parent | {"breakout_sessions": 30}),
    }
    bind_probe_receipt(request, response, duplicate)
    with pytest.raises(Block, match="duplicate probe policy mismatch"):
        bind_probe_receipt(request, response, duplicate | {"policy_hash": "f" * 64})
