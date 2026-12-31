"""Read-only prior receipt projection at the real native mock recurrent path."""
import copy
import json
import httpx
import pytest

from core.selection import continuous as c, evidence_provenance as ep, composable_continuous as cmp
from scripts.recurrent_dev import Run, R0, TASKS, H, m, limit
from tests.test_recurrent_stage import world


def _run(folder, *, enabled, abstain, failure=None):
    posts = []
    worlds = {k: world(i) for i, k in enumerate(TASKS)}

    def handler(req):
        app = limit(False)
        if req.method == "GET":
            assert "authorization" not in req.headers
            route = dict(tag="kt/mxfp4", name="KT | "+app["model_snapshot"], provider_name="KT",
                         supported_parameters=["max_tokens", "response_format", "structured_outputs", "reasoning"],
                         context_length=1048576, max_completion_tokens=2048,
                         pricing={"prompt": "0.00000035", "completion": "0.000009"})
            return httpx.Response(200, json={"data": dict(id=app["model"], endpoints=[route])})
        body = json.loads(req.content)
        message = json.loads(body["messages"][1]["content"])
        q, agent = message["request"], message["agent"]
        posts.append(copy.deepcopy(q))
        assert agent == R0.agent and body["reasoning"] == {"effort": "medium", "exclude": True}
        assert body["max_tokens"] == 2048 and body["provider"]["allow_fallbacks"] is False
        slot = q["probe_slot"]
        feedback = q["sequential_feedback"]
        # Deliberately omit probe 1 in every accepted rationale citation list;
        # ABSTAIN also omits the actual current settlement if latest measured feedback exists.
        ids = q["evidence_ids"][:1]
        if slot not in (1, 2) and abstain and feedback:
            ids = []
        if feedback and feedback["evidence_id"] not in ids:
            ids.append(feedback["evidence_id"])
        if slot in (1, 2):
            exit_sessions = 5 if slot == 1 else 20
            if failure == "duplicate" and slot == 2:
                exit_sessions = 5
            if failure == "invalid" and slot == 2:
                exit_sessions = 999
            d = dict(action="PROBE", parent_policy_hash=q["incumbent_policy_hash"],
                     changes={"exit_sessions": exit_sessions},
                     decision_impact="Mock probe.")
            minimum = .001
        else:
            action = "ABSTAIN" if abstain else "KEEP"
            d = dict(action=action, policy_hash=None if abstain else q["incumbent_policy_hash"])
            minimum = .001 if abstain and q["incumbent_entries_enabled"] else 0
        raw = dict(context_sha256=q["context_sha256"], evidence_ids=ids,
                   prediction=dict(rationale="Consider both previously visible probes." if slot not in (1, 2) else
                                   "Mock receipt assertion.", metric="cagr",
                                   direction="increase", minimum_effect=minimum,
                                   prior_verdict=None if feedback is None else feedback["hypothesis_outcome"]["verdict"]),
                   decision=d)
        if q["phase"] == "continuous_commit":
            raw.update(raw.pop("decision"))
        return httpx.Response(200, json=dict(id=f"mock-{len(posts)}", model=app["model"], provider="KT",
               usage=dict(prompt_tokens=50, completion_tokens=100, cost=.000935),
               choices=[dict(finish_reason="stop", message=dict(content=json.dumps(raw)))]))

    r = Run({k: v[:2] for k, v in worlds.items()}, {k: v[2] for k, v in worlds.items()},
            folder, handler=handler, evidence_provenance=enabled)
    (folder/"scratch").mkdir()
    r.path("D1", "active", R0)
    journal = m.CampaignJournal(folder/"D1-active")
    payloads = lambda kind: [e["payload"] for e in journal.read(kind)]
    intents = payloads("dispatch_intent")
    assert [i["request"] for i in intents] == posts and len(posts) == 6
    plan = json.loads((folder/"D1-active.json").read_bytes())
    if enabled:
        assert plan["evidence_provenance"] == ep.SCHEMA
        assert plan["source_hashes"]["selection/evidence_provenance.py"] == plan["files"]["core/selection/evidence_provenance.py"]
    else:
        assert "evidence_provenance" not in plan and "core/selection/evidence_provenance.py" not in plan["files"]
    if enabled:
        for i in intents:
            _validate_historical_measurements(i["request"], journal)
    return intents, payloads("continuous_settled"), payloads("continuous_probe"), payloads("continuous_committed")


@pytest.mark.parametrize(("abstain", "failure"), [(False, None), (True, None),
                                                       (False, "duplicate"), (False, "invalid")])
def test_repaired_native_replay_keeps_actions_and_restores_citations(tmp_path, monkeypatch, abstain, failure):
    monkeypatch.setattr("core.price_volume_model._openrouter_key",
                        lambda: pytest.fail("fixture must not request a credential"))
    off = _run(tmp_path/"off", enabled=False, abstain=abstain, failure=failure)
    on = _run(tmp_path/"on", enabled=True, abstain=abstain, failure=failure)
    assert off[1:3] == on[1:3]
    assert len(off[3]) == len(on[3]) == 2
    for left, right in zip(off[3], on[3], strict=True):
        for value in (left, right):
            value["choice"].pop("context_sha256")
        assert left == right
    for left, right in zip(off[0], on[0], strict=True):
        r, q = left["request"], right["request"]
        assert left["agent"] == right["agent"]
        supplemental = q["evidence_provenance"]
        got = {x["evidence_id"] for x in supplemental["historical_receipts"]}
        expected = {eid for past in r["prior_decisions"] for eid in past["decision_evidence_ids"]}
        for past in r["prior_decisions"]:
            w = int(past["evidence_id"].split(":")[1])
            # This mock has one accepted terminal per prior boundary and no corrections.
            old = next(i["request"] for i in reversed(off[0]) if i["request"]["turn"] == w)
            visible = [old["settled_account"]["evidence_id"], *(p["evidence_id"] for p in old["probes"])]
            expected.update(visible)
            assertion = next(x for x in supplemental["prior_assertions"] if x["prior_decision_evidence_id"] == past["evidence_id"])
            assert assertion["decision_evidence_ids"] == past["decision_evidence_ids"]
            assert assertion["original_visible_receipt_ids"] == visible
        assert got == expected
        assert "not required or numerically inferable, including zero" in supplemental["metric_contract_precedence"]
        assert "Fixed P0 is a separate comparison" in supplemental["metric_contract_precedence"]
        assert supplemental["metric_availability"]["achieved_M1"]["status"] == "unavailable"
        assert q["settled_account"]["fixed_p0"] == r["settled_account"]["fixed_p0"]
        assert left["agent"] == R0.agent
        if r["turn"]:
            history = {x["evidence_id"]: x for x in supplemental["historical_receipts"]}
            originals = [e for p in r["prior_decisions"] for e in p["decision_evidence_ids"]]
            assert any(x not in originals for x in history)
            assert "window:0:probe:1" in history and "window:0:probe:2" in history
            if failure:
                failed = history["window:0:probe:2"]
                assert failed["availability"] == "not_measured" and failed["status"] == failure
                assert "candidate_measured_rows" not in failed
                if failure == "duplicate":
                    assert failed["policy_hash"] == off[2][1]["policy_hash"]
        assert not r["turn"] or got
        assert m._context({k: v for k, v in q.items() if k != "evidence_provenance"}) == r
        assert cmp.request_fits(right["agent"], q)
        correction = c._correction_request(q, right["call_id"], "x"*128)
        assert correction["evidence_provenance"] == supplemental
        assert cmp.request_fits(right["agent"], correction)
        assert H(q) == right["request_sha256"]


@pytest.mark.parametrize("edge_case", [None, "null", "disabled", "incomplete", "complete-control"],
                         ids=["eight-quarters", "null-cagr", "disabled-parent",
                              "missing-candidate-mark", "present-candidate-mark"])
def test_eight_window_provenance_native_controller(tmp_path, monkeypatch, price_volume_market_factory, edge_case):
    from scripts.continuous_research_replay import APPROVAL, QUARTERS
    from core.price_volume_research import research_prefix_digest
    from tests.test_price_volume_continuous import _prefix

    def forbidden(*args, **kwargs):
        pytest.fail("unexpected provider call or redispatch")

    monkeypatch.setattr("core.price_volume_model._openrouter_key", forbidden)
    monkeypatch.setattr("core.price_volume_model.invoke_openrouter", forbidden)
    lengths = [q[2] for q in QUARTERS]
    if edge_case == "null":
        lengths = [1, 5, 5]
    elif edge_case == "disabled":
        lengths = [6, 6, 6, 6]
    elif edge_case in ("incomplete", "complete-control"):
        lengths = [6, 6, 6]
    incomplete_control = edge_case in ("incomplete", "complete-control")
    expected_calls = 3 * (len(lengths) - 1)
    data = price_volume_market_factory(
        sessions=200 + sum(lengths),
        tickers=("AAA", "BBB"),
        close_overrides={("AAA", 200): 23} if incomplete_control else
                        {("AAA", 200 + 63*i): 23 for i in range(8)},
        volume_overrides={("AAA", 200): 1300} if incomplete_control else
                         {("AAA", 200 + 63*i): 2500 for i in range(8)},
        missing_bars={("AAA", 202)} if edge_case == "incomplete" else None,
    )
    sessions = data["sessions"]
    start = 200
    windows = []
    for length in lengths:
        part = sessions[start:start+length]
        windows.append(c.Window(part, research_prefix_digest(_prefix(data, part[-1]), part[-1])))
        start += length
    windows = tuple(windows)
    warmup = sessions[:200]
    scratch = tmp_path/"scratch"
    scratch.mkdir()

    def run(enabled):
        output = tmp_path/("on-long" if enabled else "off-long")
        plan = c.plan_composable_replay(warmup, windows, R0)
        plan.pop("plan_sha256")
        plan.update(mode=c.NATIVE_COMPOSABLE_MODE,
                    matched_evidence_bytes=cmp.MATCHED_BASE_BYTES,
                    grammar_request_bytes=cmp.EXTRA_GRAMMAR_BYTES,
                    approval=dict(APPROVAL), paid_execution=c.paid_execution(output),
                    max_provider_cost_usd=APPROVAL["total_usd"],
                    route=dict(model=APPROVAL["model"], endpoint=APPROVAL["endpoint"],
                               reasoning_effort="medium", allow_fallbacks=False))
        plan = c.enable_evidence_provenance(plan) if enabled else {**plan, "plan_sha256": H(plan)}
        prepared = []
        calls = []
        def before(call_id, agent, q):
            assert H(agent) == R0.sha256 and cmp.request_fits(agent, q)
            prepared.append((call_id, H(q)))
        def worker(agent, q, *, runtime, worker_dir):
            assert prepared[-1] == (runtime["native_call_id"], H(q))
            assert runtime["reasoning_effort"] == "medium" and runtime["approval"] == APPROVAL
            calls.append(q)
            slot = q["probe_slot"]
            feedback = q["sequential_feedback"]
            ids = list(q["evidence_ids"]) if slot not in (1, 2) else q["evidence_ids"][:1]
            if feedback and feedback["evidence_id"] not in ids:
                ids.append(feedback["evidence_id"])
            metric = "cagr"
            minimum = .001 if slot else 0
            if edge_case == "disabled" and slot in (1, 2):
                metric = "max_drawdown" if slot == 1 else "closed_trades"
                minimum = .001 if slot == 1 else 1
            if slot in (1, 2):
                if incomplete_control and q["turn"] == 0:
                    parent_hash = q["incumbent_policy_hash"] if slot == 1 else q["probes"][0]["policy_hash"]
                    changes = {"volume_multiplier": 1.25} if slot == 1 else {"exit_sessions": 5}
                else:
                    parent_hash = q["incumbent_policy_hash"]
                    changes = {"exit_sessions": 5 if slot == 1 else 20}
                decision = dict(action="PROBE", parent_policy_hash=parent_hash, changes=changes,
                                decision_impact="Mock bounded experiment.")
            else:
                action = "ABSTAIN" if edge_case == "disabled" else "KEEP"
                decision = dict(action=action, policy_hash=None if action == "ABSTAIN" else q["incumbent_policy_hash"])
                minimum = .001 if action == "ABSTAIN" and q["incumbent_entries_enabled"] else 0
            raw = dict(context_sha256=q["context_sha256"], evidence_ids=ids,
                       prediction=dict(rationale="Mock evidence assertion.", metric=metric, direction="increase",
                                       minimum_effect=minimum,
                                       prior_verdict=None if feedback is None else feedback["hypothesis_outcome"]["verdict"]),
                       decision=decision)
            if q["phase"] == "continuous_commit":
                raw.update(raw.pop("decision"))
            return dict(status="complete", provider_response_id=f"synthetic-{len(calls)}",
                        provider="KT", route=APPROVAL["endpoint"], response_model=APPROVAL["model"],
                        catalog_attested_snapshot=APPROVAL["model_snapshot"], elapsed_seconds=0,
                        usage=dict(input_tokens=50, output_tokens=100), provider_cost_usd="0", response=raw)
        def replay(w, b):
            return c._run_locked(output, plan, warmup, windows, R0, plan["plan_sha256"],
                                 lambda end: _prefix(data, end), w, scratch, APPROVAL, b)

        actual = replay(worker, before)
        assert len(calls) == len(prepared) == expected_calls and len(actual["settlements"]) == len(lengths)
        assert len(actual["commitments"]) == len(lengths) - 1 and not actual["carry_forwards"]
        journal = m.CampaignJournal(output)
        before_sha = m.file_hash(journal.database)
        claim = c.paid_execution(output)["claim"]
        from pathlib import Path
        claim_path = Path(claim)/"once.jsonl"
        claim_bytes = claim_path.read_bytes()
        assert len(claim_bytes.splitlines()) == expected_calls + 1
        assert replay(forbidden, forbidden) == actual
        assert m.file_hash(journal.database) == before_sha and claim_path.read_bytes() == claim_bytes
        if enabled:
            trajectory = H({"plan_sha256": plan["plan_sha256"],
                            "first_visible_settlement_sha256": H(actual["settlements"][0])})
            for q in calls:
                supplement = q["evidence_provenance"]
                assert supplement["trajectory_sha256"] == trajectory
                assert all(r["trajectory_sha256"] == trajectory for r in supplement["historical_receipts"])
                _validate_historical_measurements(q, journal)
            if edge_case == "incomplete":
                events = journal.read()
                idx = next(i for i, event in enumerate(events) if event["event_type"] == "dispatch_intent"
                           and event["payload"]["request"]["turn"] == 1)
                old = events[idx]["payload"]["request"]
                native = m._context({k: v for k, v in old.items() if k != "evidence_provenance"})
                prefix = copy.deepcopy(events[:idx])
                probe = next(e["payload"] for e in prefix if e["event_type"] == "continuous_probe"
                             and e["payload"]["evidence_id"] == "window:0:probe:1")
                assert probe["metrics"]["base"] == {"status":"incomplete", "metrics":None}
                settling = next(e["payload"] for e in prefix if e["event_type"] == "continuous_settled")
                probe["metrics"]["base"] = copy.deepcopy(settling["portfolio"]["base"])
                with pytest.raises(ValueError, match="probe differs"):
                    ep.project(native, R0.agent, prefix, plan["plan_sha256"])
        return actual, calls

    off, off_calls = run(False)
    on, on_calls = run(True)
    assert off["account"] == on["account"] and off["fixed_p0"] == on["fixed_p0"]
    assert off["settlements"] == on["settlements"]
    for left, right in zip(off["commitments"], on["commitments"], strict=True):
        left["choice"].pop("context_sha256")
        right["choice"].pop("context_sha256")
        assert left == right
    for a, b in zip(off_calls, on_calls, strict=True):
        sup = b["evidence_provenance"]
        expected = {eid for prior in a["prior_decisions"] for eid in prior["decision_evidence_ids"]}
        for prior in a["prior_decisions"]:
            w = int(prior["evidence_id"].split(":")[1])
            old = next(q for q in reversed(off_calls) if q["turn"] == w)
            visible = [old["settled_account"]["evidence_id"], *(p["evidence_id"] for p in old["probes"])]
            expected.update(visible)
            assertion = next(x for x in sup["prior_assertions"] if x["prior_decision_evidence_id"] == prior["evidence_id"])
            assert assertion["decision_evidence_ids"] == prior["decision_evidence_ids"]
            assert assertion["original_visible_receipt_ids"] == visible
        assert expected == {rec["evidence_id"] for rec in sup["historical_receipts"]}
        assert cmp.request_fits(R0.agent, c._correction_request(b, "window:8:decision:1", "x"*128))
        assert m._context({k: v for k, v in b.items() if k != "evidence_provenance"}) == a
        assert cmp.request_fits(R0.agent, b)

    if edge_case == "null":
        q = next(q for q in reversed(on_calls) if q["turn"] == 1)
        historical = {r["evidence_id"]: r for r in q["evidence_provenance"]["historical_receipts"]}
        settlement = historical["window:0:settled"]
        for name in ("portfolio", "fixed_p0"):
            assert all(row["metrics"]["cagr"] is None
                       for row in _read_measurement_rows(q, settlement["record"][name]).values())
        for key in ("window:0:probe:1", "window:0:probe:2"):
            rec = historical[key]
            assert rec["availability"] == "recorded_same_run"
            assert rec["forecast_verdict"] == "inconclusive"
            assert rec["forecast_effect_availability"] == "unavailable_in_recorded_receipts"
            for comparison in rec["comparisons_by_cost"].values():
                assert comparison["candidate_value"] is None and comparison["parent_value"] is None
                assert comparison["actual_candidate_minus_parent"] is None
                assert comparison["forecast_direction_signed_effect"] is None
    elif edge_case == "disabled":
        q = next(q for q in reversed(on_calls) if q["turn"] == 2)
        historical = {r["evidence_id"]: r for r in q["evidence_provenance"]["historical_receipts"]}
        for key, field in (("window:1:probe:1", "max_window_drawdown"),
                           ("window:1:probe:2", "closed_trades")):
            rec = historical[key]
            assert rec["availability"] == "recorded_same_run"
            assert rec["parent_operand_source"] == "window:1:settled"
            assert rec["parent_operand_field"] == "matched_entry_feedback.entries_on." + field
            assert rec["parent_operand_availability"] == "recorded"
            assert rec["forecast_effect_availability"] == "recorded"
            assert all(v["parent_value"] is not None and v["actual_candidate_minus_parent"] is not None
                       for v in rec["comparisons_by_cost"].values())
    elif incomplete_control:
        q = next(q for q in reversed(on_calls) if q["turn"] == 1)
        historical = {r["evidence_id"]: r for r in q["evidence_provenance"]["historical_receipts"]}
        first, second = (historical[f"window:0:probe:{i}"] for i in (1, 2))
        assert first["parent_operand_source"] == "window:0:settled"
        assert second["parent_operand_source"] == "window:0:probe:1"
        for rec in (first, second):
            assert rec["availability"] == "recorded_same_run"
            rows = _read_measurement_rows(q, rec["candidate_measured_rows"])
            if edge_case == "incomplete":
                assert all(row == {"status":"incomplete", "metrics":None} for row in rows.values())
                assert rec["forecast_verdict"] == "inconclusive"
                assert rec["forecast_effect_availability"] == "unavailable_in_recorded_receipts"
                assert all(v["candidate_value"] is None and v["actual_candidate_minus_parent"] is None
                           and v["forecast_direction_signed_effect"] is None
                           for v in rec["comparisons_by_cost"].values())
            else:
                assert all(row["status"] == "complete" for row in rows.values())
                assert rec["forecast_effect_availability"] == "recorded"
                assert all(v["candidate_value"] is not None and v["parent_value"] is not None
                           for v in rec["comparisons_by_cost"].values())
        if edge_case == "incomplete":
            assert first["parent_operand_availability"] == "recorded"
            assert all(v["parent_value"] is not None for v in first["comparisons_by_cost"].values())
            assert second["parent_operand_availability"] == "unavailable_in_recorded_receipts"
            assert all(v["parent_value"] is None for v in second["comparisons_by_cost"].values())


def _read_measurement_rows(q, refs):
    table = q["evidence_provenance"]["measurement_table"]
    assert table["row_fields"] == ["status", "metrics", "diagnostics"]
    def decode(i):
        status, metrics, diagnostics = table["rows"][i]
        if status == "incomplete":
            assert metrics is None and diagnostics is None
            return {"status":"incomplete", "metrics":None}
        return {"status":status,
                "metrics":dict(zip(table["metric_fields"], metrics, strict=True)),
                "diagnostics":dict(zip(table["diagnostic_fields"], diagnostics, strict=True))}
    return {lane: decode(i) for lane, i in refs.items()}


def _validate_historical_measurements(q, journal):
    source = {e["payload"]["evidence_id"]: e["payload"] for e in journal.read()
              if e["event_type"] in ("continuous_settled", "continuous_probe", "continuous_committed")}
    for rec in q["evidence_provenance"]["historical_receipts"]:
        actual = source[rec["evidence_id"]]
        assert H(actual) == rec["receipt_sha256"]
        if rec["kind"] == "settlement":
            for name in ("portfolio", "fixed_p0"):
                assert _read_measurement_rows(q, rec["record"][name]) == actual[name]
            for k, v in rec["record"].items():
                if k not in ("portfolio", "fixed_p0"):
                    assert actual[k] == v
        elif rec["kind"] == "probe" and rec["availability"] == "not_measured":
            assert rec["status"] == actual["status"] and rec["reason"] == actual["reason"]
            assert rec.get("policy_hash") == actual.get("policy_hash")
        elif rec["kind"] == "probe" and rec["availability"] == "recorded_same_run":
            assert _read_measurement_rows(q, rec["candidate_measured_rows"]) == actual["metrics"]
            field = rec["parent_operand_field"]
            if field is not None:
                assert rec["parent_operand_availability"] == "recorded"
                parent = source[rec["parent_operand_source"]]
                field_name = field.rsplit(".", 1)[1]
                for lane, comp in rec["comparisons_by_cost"].items():
                    assert comp["parent_value"] == parent["matched_entry_feedback"]["entries_on"][lane][field_name]
                    assert comp["actual_candidate_minus_parent"] == comp["candidate_value"] - comp["parent_value"]
