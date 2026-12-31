from copy import deepcopy
import hashlib
import json
import sqlite3
from unittest.mock import patch

import httpx
import pytest

from core.method_revision_native import MODE, AUTHOR_REQUEST_BYTES, scope_target, scoped_candidate
from core.recurrent_stage import CAPS, H, m, t
from scripts import continuous_research_replay as n
from scripts.fresh_method_stage import FreshSteps, RUNTIME, fixture_scope
from scripts.recurrent_dev import R0, TASKS
from tests.test_method_revision_fixture import NEW1, NEW2
from tests.test_recurrent_stage import old, world


def runner(tmp_path, behavior):
    path = tmp_path / "run"
    variants = {k: world(i) for i, k in enumerate(TASKS)}
    requests = []

    def handle(req):
        if req.method == "GET":
            route = dict(tag="kt/mxfp4", name="KT | " + n.APPROVAL["model_snapshot"], provider_name="KT",
                         supported_parameters=["max_tokens", "response_format", "structured_outputs", "reasoning"],
                         context_length=1048576, max_completion_tokens=2048,
                         pricing={"prompt": "0.00000035", "completion": "0.000009"})
            return httpx.Response(200, json={"data": dict(id=n.APPROVAL["model"], endpoints=[route])})
        payload = json.loads(req.content)
        msg = json.loads(payload["messages"][1]["content"])
        a, q = msg["agent"], msg["request"]
        requests.append((q, hashlib.sha256(req.content).hexdigest()))
        if q["phase"] == "self_revision":
            assert q["mode"] == MODE
            if behavior == "transport-failure":
                return httpx.Response(400, content=b"PRIVATE_BODY_NEVER_PERSIST",
                    headers={"X-Should-Retry": "false", "X-Private": "PRIVATE_HEADER_NEVER_PERSIST"})
            packet = q["evidence_packet"]
            assert q["author_request_bytes"] == AUTHOR_REQUEST_BYTES
            assert packet["immutable_protocol"]["author_request_bytes"] == AUTHOR_REQUEST_BYTES
            assert len(m.canonical_json_bytes({"agent":a,"request":q})) <= AUTHOR_REQUEST_BYTES
            # Reconcile author-visible model assertions to the exact prior
            # own-stage wire and settled receipt, never from a later task.
            journal = m.CampaignJournal(path / f'D{q["generation"]}-active')
            dispatched = {e["payload"]["call_id"]:e["payload"] for e in journal.read("dispatch_intent")}
            returned = {e["payload"]["call_id"]:e["payload"]["result"] for e in journal.read("worker_settled")}
            audit = packet["actual_call_audit"]
            assert len(audit["calls"]) == len(dispatched)
            for vector in audit["calls"]:
                call = dict(zip(audit["call_fields"], vector, strict=True))
                cid = call["call_id"]
                original = dispatched[cid]["request"]
                assert call["request_sha256"] == H(original)
                assert call["worker_receipt_sha256"] == H(returned[cid])
                assert call["rationale"] == returned[cid]["response"]["prediction"]["rationale"]
                assert call["visible_evidence_ids"] == original["evidence_ids"]
                assert call["allowed_parent_policy_hashes"] == original["allowed_parent_policy_hashes"]
                assert call["historical_reasoning_only_ids"] == [r["evidence_id"]
                    for r in original["evidence_provenance"]["historical_receipts"]]
            seen = {e["payload"]["evidence_id"]:e["payload"] for k in
                    ("continuous_settled","continuous_probe","continuous_committed") for e in journal.read(k)}
            table = audit["measurement_table"]
            def decode(refs):
                result = {}
                for lane, index in refs.items():
                    status, metrics, diagnostics = table["rows"][index]
                    result[lane] = ({"status":"incomplete","metrics":None} if status == "incomplete" else
                        {"status":status,"metrics":dict(zip(table["metric_fields"],metrics,strict=True)),
                         "diagnostics":dict(zip(table["diagnostic_fields"],diagnostics,strict=True))})
                return result
            for key, entry in audit["visible_receipts"].items():
                assert entry[1] == H(seen[key])
                if entry[0] == "continuous_settled":
                    assert decode(entry[4]) == seen[key]["portfolio"] and decode(entry[5]) == seen[key]["fixed_p0"]
                elif entry[0] == "continuous_probe" and entry[4] is not None:
                    assert decode(entry[4]) == seen[key]["metrics"]
            assert all(r["evidence_id"].startswith(f'D{q["generation"]}:') for r in packet["development_memory"])
            contract = packet["immutable_protocol"]["rules"]["forecast"]
            for row in packet["development_memory"]:
                for vector in row["research_calls"]:
                    call = dict(zip(packet["format"]["calls"], vector, strict=True))
                    assert "prior_feedback" in call and "cited_evidence_ids" in call
                    v = contract["variants"][call["actual_hypothesis_contract_index"]]
                    assert v["unchanged_action"] == ("KEEP" if call["incumbent_entries_enabled"] else "ABSTAIN")
                    assert all(k in contract["base"] for k in ("test", "minimum_effect", "feedback"))
                    assert all(k in contract["clauses"] for k in ("probe_comparator", "probe_threshold", "carry_feedback"))
            schema = payload["response_format"]["json_schema"]["schema"]
            assert schema["properties"]["packet_sha256"]["enum"] == [q["packet_sha256"]]
            raw = dict(outcome="NO_CHANGE", packet_sha256=q["packet_sha256"], parent_sha256=H(a), edits=[],
                       evidence_ids=[], rationale="No new method supported.", expected_observable_difference="")
            if behavior in ("propose", "recurrent"):
                note = (NEW1 if q["generation"] == 1 else NEW2) if behavior == "recurrent" else (
                    "Check whether the measured sign agrees with its stated comparator."
                )
                raw.update(outcome="PROPOSE", edits=[dict(field="research_notes", before=a["research_notes"],
                    after=a["research_notes"] + "\n" + note)],
                    evidence_ids=[packet["development_memory"][0]["evidence_id"]],
                    expected_observable_difference="Explicitly distinguish signed changes from raw returns.")
        else:
            assert "evidence_packet" not in q and "author_request_bytes" not in q
            assert "evidence_provenance" in q
            raw = old.scripted(old.ROOT.agent, q)["response"]
            if behavior in ("maximum-probes", "oversized-author") and len(q["probes"]) < 2:
                raw["decision"] = dict(action="PROBE", parent_policy_hash=q["incumbent_policy_hash"],
                    changes={"volume_multiplier": (1.25, 1.75)[len(q["probes"])],},
                    decision_impact="Test eligibility before either retaining or re-evaluating the incumbent.")
                raw["prediction"]["rationale"] = "Measure the signed effect against the cited same-window parent."
            elif behavior == "recurrent" and q["settled_account"]["end"][:4] not in ("2010", "2014"):
                if q["turn"]:
                    raw["decision"] = dict(action="ABSTAIN", policy_hash=None)
                    raw["prediction"]["direction"] = "decrease"
                elif not q["probes"]:
                    raw["decision"] = dict(action="PROBE", parent_policy_hash=q["incumbent_policy_hash"],
                        changes={"volume_multiplier": 1.25 if NEW1 in a["research_notes"] and
                                 NEW2 not in a["research_notes"] else 1.75}, decision_impact="Test eligibility.")
                else:
                    probe = q["probes"][0]
                    assert probe["eligible"]
                    raw["decision"] = dict(action="ADOPT", policy_hash=probe["policy_hash"])
        if behavior in ("maximum-probes", "oversized-author") and q["phase"] != "self_revision":
            # Deliberately contradictory model claim; the author sees literal
            # original wording next to the measured source, not a human verdict.
            raw["prediction"]["rationale"] += " Current settled base CAGR is exactly 9999."
            raw["prediction"]["rationale"] += " Ethical source comparison applicable only to this settled test." * (
                16 if behavior == "maximum-probes" else 40)
        if q["phase"] == "continuous_commit":
            raw.update(raw.pop("decision"))
        return httpx.Response(200, json=dict(id=f"test-{len(requests)}", model=n.APPROVAL["model"], provider="KT",
            usage=dict(prompt_tokens=50, completion_tokens=100, cost=0.000935),
            choices=[dict(finish_reason="stop", message=dict(content=json.dumps(raw)))]))

    def read_next(reviews=None):
        run = FreshSteps({k: w[:2] for k, w in variants.items()}, {k: w[2] for k, w in variants.items()}, path,
                         registry="f" * 64, scope=fixture_scope(), handler=handle, reviews=reviews)
        run.next()
        return run

    return path, requests, read_next


def grant_for(run):
    p = run.current
    stage = p["task"] + "-" + p["role"]
    reject = p["disposition"] == "scope-reject"
    result = dict(grant_id=f"{len(run.done):032x}", verification_sha256="0" * 64,
        owner_scope_sha256=H(run.scope), owner_message_id=run.scope["owner_message_id"], root_sha256=run.pin,
        child_sha256=p["plan_sha256"], previous=run.prev, stage=stage, platform=RUNTIME, parent=p["lineage"],
        candidate=p["scope_review"], semantic_reviews=run.pending_reviews,
        max_calls=0 if reject else CAPS[stage], prior_calls=run.count,
        decision="scope-reject" if reject else "dispatch")
    if reject:
        result["reason"] = "non-method-change"
    return result


def execute(run, grant=None):
    grant = grant_for(run) if grant is None else grant
    with patch.object(t, "_openrouter_key", side_effect=AssertionError("offline test cannot access credentials")) as key:
        out = run.execute(grant, approved_root=run.pin, approved_child=run.current["plan_sha256"],
                          grant_sha256=H(grant), observed_runtime=RUNTIME)
        key.assert_not_called()
    return out


def test_typed_native_stages_no_change_preserve_parent_and_wire(tmp_path):
    folder, requests, nxt = runner(tmp_path, "none")
    for name in ("D1-active", "D1-revision", "D2-active", "D2-revision"):
        state = nxt()
        assert "-".join(state.current[x] for x in ("task", "role")) == name
        g = grant_for(state)
        with pytest.raises(m.CampaignBlocked):
            execute(state, {**g, "previous": "0" * 64})
        execute(state, g)
        with pytest.raises(m.CampaignBlocked):
            execute(state, g)
    state = nxt()
    assert state.status()["complete"] and state.active.contents == R0.contents
    assert [g["disposition"] for g in state.gates] == ["skip-no_change", "skip-no_change"]
    assert not any(p.name.startswith("Q") for p in folder.iterdir())
    with sqlite3.connect(folder / "global.sqlite3") as db:
        author_wires = db.execute("SELECT wire FROM calls WHERE stage LIKE '%-revision' ORDER BY stage").fetchall()
    assert author_wires == [(w,) for q, w in requests if q["phase"] == "self_revision"]


def test_matched_author_scope_needs_two_exact_receipts(tmp_path):
    folder, requests, nxt = runner(tmp_path, "propose")
    execute(nxt())
    execute(nxt())
    state = nxt()
    assert state.current is None and state.needs_review and not state.status()["complete"]
    audit = state.needs_review["audit"]
    target = scope_target(state, audit)
    good = [dict(reviewer=f"verifier-{i}", review_completion=f"completion-{i}", target=target,
                 verdict="method_only", reason=None) for i in (0, 1)]
    best, reasons = scoped_candidate(state, audit, good)
    assert best is not None and not reasons
    assert not best.agent["evidence_ids"] and best.agent["parent_agent_hash"] == R0.sha256
    forged = deepcopy(good)
    forged[1]["target"]["audit_sha256"] = "5" * 64
    with pytest.raises(m.CampaignBlocked):
        nxt(forged)
    with pytest.raises(m.CampaignBlocked):
        nxt([good[0]] * 2)
    valid = nxt(good)
    assert valid.current["scope_review"] == best.sha256 and valid.current["semantic_reviews_sha256"] == H(good)
    assert not (folder / "Q1-parent").exists()
    blocked = deepcopy(good)
    blocked[1].update(verdict="reject", reason="fixed_trading_action")
    state = nxt(blocked)
    assert state.current["disposition"] == "scope-reject"
    before = len(requests)
    execute(state)
    assert before == len(requests) and not (folder / "Q1-parent").exists()
    changed = nxt()
    assert changed.current["task"] == "D2" and changed.active.contents == R0.contents


def reviews_for(run):
    target = run.needs_review["target"]
    return [dict(reviewer=f"specialist-{i}", review_completion=f"review-{target['task']}-{i}", target=target,
                 verdict="method_only", reason=None) for i in range(2)]


def test_two_admitted_cycles_accept_then_retain_and_audit(tmp_path):
    folder, requests, nxt = runner(tmp_path, "recurrent")
    stages = ("D1-active", "D1-revision", "Q1-parent", "Q1-challenger", "D2-active", "D2-revision",
              "Q2-parent", "Q2-challenger", "Q3-original", "Q3-retained")
    for stage in stages:
        state = nxt()
        if stage in ("Q1-parent", "Q2-parent"):
            assert state.current is None and state.needs_review and not (folder / stage).exists()
            state = nxt(reviews_for(state))
            assert state.current["disposition"] == "paid"
            bad = {**grant_for(state), "semantic_reviews": None}
            with pytest.raises(m.CampaignBlocked):
                execute(state, bad)
        assert "-".join(state.current[k] for k in ("task", "role")) == stage
        execute(state)
    final = nxt()
    assert final.status()["complete"] and tuple(final.done) == stages and final.count == len(requests)
    assert [g["disposition"] for g in final.gates] == ["accept", "retain"]
    assert NEW1 in final.active.agent["research_notes"] and NEW2 not in final.active.agent["research_notes"]
    for stage in ("Q1-parent", "Q1-challenger", "Q2-parent", "Q2-challenger"):
        a = json.loads((folder / (stage + ".authority")).read_text())
        assert len(a["semantic_reviews"]) == 2 and a["candidate"]
    assert json.loads((folder / "Q3-original/report.json").read_text())["parent"] == R0.sha256
    assert json.loads((folder / "Q3-retained/report.json").read_text())["parent"] == final.active.sha256


def test_author_packet_contains_both_full_probe_slots_and_settlement_comparisons(tmp_path):
    _, requests, nxt = runner(tmp_path, "maximum-probes")
    execute(nxt())
    assert len(requests) == 6
    state = nxt()
    assert state.current["task"] == "D1" and state.current["role"] == "revision"
    execute(state)
    q, _ = requests[-1]
    assert q["phase"] == "self_revision"
    rows = q["evidence_packet"]["development_memory"]
    assert len(rows) == 2 and all(len(r["research_calls"]) == 3 and len(r["probes"]) == 2 for r in rows)
    shape = q["evidence_packet"]["format"]
    assert all(p[2][shape["probe_result"].index("status")] == "measured" for row in rows for p in row["probes"])
    assert all(set(row["assessment"][shape["assessment"].index("outcomes")]) ==
               {"candidate", "continue", "entry_toggle"} for row in rows)
    audit = q["evidence_packet"]["actual_call_audit"]
    for vector in audit["calls"]:
        call = dict(zip(audit["call_fields"],vector,strict=True))
        assert "Current settled base CAGR is exactly 9999." in call["rationale"]
        assert len(call["rationale"]) > 160
    table = audit["measurement_table"]
    for entry in audit["visible_receipts"].values():
        if entry[0] == "continuous_settled":
            actual = table["rows"][entry[4]["base"]][1][table["metric_fields"].index("cagr")]
            assert actual != 9999


def test_oversized_author_packet_fails_before_a_new_author_dispatch(tmp_path):
    folder, requests, nxt = runner(tmp_path, "oversized-author")
    execute(nxt())
    assert len(requests) == 6
    with pytest.raises(m.CampaignBlocked):
        nxt()
    assert len(requests) == 6 and not (folder/"D1-revision").exists()



def test_native_author_projection_binds_legal_ast_and_reset():
    from core.researcher_method_contract import Block, bind_probe_receipt
    from core.selection.continuous import P0
    from core.selection import composable_continuous as cmp

    candidate = P0
    expression = {"atoms": [{"feature": "close_location", "window": None,
                              "op": ">=", "threshold": 0.75}]}
    for value in (expression, None):
        parent = candidate
        parent_hash = H(parent.settings())
        q = m._context(dict(phase="continuous_native_optional", turn=0, probe_slot=1,
            allowed_parent_policy_hashes=[parent_hash], measured_policies={parent_hash: parent.settings()},
            strategy_space=cmp.SPACE, evidence_ids=["settled"], sequential_feedback=None))
        pred = dict(metric="cagr", direction="increase", minimum_effect=0.001, prior_verdict=None,
                    rationale="Compare against the measured parent.")
        raw = dict(context_sha256=q["context_sha256"], evidence_ids=["settled"], prediction=pred,
            decision=dict(action="PROBE", parent_policy_hash=parent_hash, changes={"entry_expression": value},
                          decision_impact="Test whether the entry mechanism improves the measure."))
        flat = {**{k: v for k, v in raw.items() if k != "decision"}, "parent_policy_hash": parent_hash,
                "changes": {"entry_expression": value}}
        _, candidate, _ = cmp.resolve(flat, q, {parent_hash: parent})
        assert candidate is not None
        receipt = dict(status="measured", evidence_id="window:0:probe:1", policy=candidate.settings(),
            policy_hash=H(candidate.settings()), parent_policy_hash=parent_hash, prediction=pred,
            change=dict(field="entry_expression", **{"from": parent.settings().get("entry_expression")},
                        to=candidate.settings().get("entry_expression")))
        bind_probe_receipt(q, raw, receipt, native=True)
        with pytest.raises(Block):
            bind_probe_receipt(q, raw, {**receipt, "policy_hash": "f" * 64}, native=True)
    assert candidate.settings() == P0.settings()


def test_native_author_projection_requires_exact_correction_lineage():
    from core.researcher_method_contract import _valid_development_dispatch
    from core.selection.continuous import _correction_request

    old = m._context(dict(phase="continuous_native_optional", turn=0, probe_slot=1))
    original_call = "window:0:decision:1"
    q = _correction_request(old, original_call, "wrong hash")
    sent = {original_call: (old, H(old), "prior-settlement")}
    assert _valid_development_dispatch(q, "window:0:correction", sent, True)
    assert not _valid_development_dispatch(q, "window:0:correction", sent, False)
    assert not _valid_development_dispatch(q, "window:1:correction", sent, True)
    assert not _valid_development_dispatch({**q, "correction": {**q["correction"], "original_context_sha256": "bad"}},
                                           "window:0:correction", sent, True)



def test_unsettled_transport_failure_records_only_safe_categories(tmp_path):
    from core.recurrent_stage import _transport_failure_metadata

    folder, requests, nxt = runner(tmp_path, "transport-failure")
    execute(nxt())
    revision = nxt()
    before = len(requests)
    with pytest.raises(m.CampaignBlocked):
        execute(revision)
    assert len(requests) == before + 1
    journal = m.CampaignJournal(folder / "D1-revision")
    assert len(journal.read("dispatch_intent")) == 1
    assert len(journal.read("worker_failed")) == 1 and not journal.read("worker_settled")
    (event,) = journal.read("native_transport_failure_metadata")
    diagnostic = event["payload"]["diagnostic"]
    assert diagnostic == dict(status="worker_failed", stage="generation", http_method="POST", http_status=400,
        retry_allowed=False, error_type=None, reason=None, provider_present=False, provider_matches=False,
        response_id_present=False, usage_present=False, cost_present=False)
    assert b"PRIVATE_BODY_NEVER_PERSIST" not in journal.database.read_bytes()
    assert b"PRIVATE_HEADER_NEVER_PERSIST" not in journal.database.read_bytes()
    hostile = _transport_failure_metadata(dict(status="SECRET", stage="SECRET", error_type="SECRET",
        provider_reason="SECRET", provider="SECRET", provider_response_id="SECRET", usage={},
        http_status=900, retry_allowed="SECRET", exception="SECRET", raw_body="SECRET"))
    assert "SECRET" not in json.dumps(hostile) and hostile["provider_present"] and not hostile["provider_matches"]
    with sqlite3.connect(folder / "global.sqlite3") as db:
        dispatch, wire, receipt, charge, cost = db.execute(
            "SELECT dispatch,wire,receipt,charge,cost FROM calls WHERE stage='D1-revision'").fetchone()
    assert dispatch == event["payload"]["dispatch_sha256"] and wire and receipt is charge is cost is None
    with pytest.raises(m.CampaignBlocked):
        nxt()
    assert len(requests) == before + 1


def test_successful_transport_remains_settled_without_new_diagnostic(tmp_path):
    folder, requests, nxt = runner(tmp_path, "none")
    execute(nxt())
    execute(nxt())
    assert nxt().current["task"] == "D2"
    for stage in ("D1-active", "D1-revision"):
        journal = m.CampaignJournal(folder / stage)
        assert journal.read("worker_settled") and not journal.read("native_transport_failure_metadata")
    with sqlite3.connect(folder / "global.sqlite3") as db:
        assert db.execute("SELECT count(*) FROM calls WHERE charge IS NULL OR receipt IS NULL OR cost IS NULL").fetchone() == (0,)
    assert len(requests) == 3


def test_author_audit_rejects_late_omitted_forged_or_wrong_source(tmp_path):
    from core.method_revision_native import _audit_evidence
    from core.researcher_method_contract import project, read_journal
    folder, requests, nxt = runner(tmp_path, "maximum-probes")
    execute(nxt())
    before = len(requests)
    state = nxt()
    assert state.current["role"] == "revision"
    plan = json.loads((folder/"D1-active.json").read_bytes())
    report = json.loads((folder/"D1-active/report.json").read_bytes())
    events = read_journal((folder/"D1-active/events.sqlite3").read_bytes())
    rows = project("D1", events, plan, report, R0.contents, native=True)
    assert _audit_evidence(events, rows, plan, R0)["calls"]
    for variant in ("late", "omitted", "wrong-source", "false-rationale"):
        e, r = deepcopy(events), deepcopy(rows)
        if variant == "false-rationale":
            worker = next(p for kind, p in e if kind == "worker_settled")
            worker["result"]["response"]["prediction"]["rationale"] += " Forged."
        else:
            target = next(p for kind, p in e if kind == "dispatch_intent"
                          and p["request"]["turn"] == 0
                          and (p["request"]["probe_slot"] == 1 if variant == "late"
                               else len(p["request"]["probes"]) == 2))
            request = target["request"]
            if variant == "late":
                request["evidence_ids"].append("window:0:probe:1")
            elif variant == "omitted":
                request["evidence_ids"].remove("window:0:probe:2")
            else:
                request["probes"][0]["metrics"]["base"]["metrics"]["cagr"] += 1
            request = m._context(request)
            target["request"] = request
            target["request_sha256"] = H(request)
            call = next(c for row in r for c in row["research_calls"] if c["call_id"] == target["call_id"])
            call["request_sha256"] = H(request)
        with pytest.raises((m.CampaignBlocked, ValueError)):
            _audit_evidence(e, r, plan, R0)
    assert len(requests) == before and not (folder/"D1-revision").exists()


def test_author_envelope_cannot_expand_non_author_or_unbound_request(tmp_path):
    journal = m.CampaignJournal(tmp_path/"journal", create_identity={"fixture":True})
    def forbidden(*args, **kwargs):
        pytest.fail("unbound author envelope reached callback")
    for phase, runtime in (("continuous_commit", {"author_plan":{}}), ("self_revision", {})):
        request = m._context(dict(phase=phase, mode=MODE, author_request_bytes=AUTHOR_REQUEST_BYTES,
                                  data="x" * (m.MAX_REQUEST_BYTES + 1)))
        with pytest.raises(m.CampaignBlocked, match="author request"):
            m._dispatch_once(journal, call_id="bad", agent=R0.agent, request=request,
                             runtime=runtime, worker=forbidden, comparison_limit=1, before_dispatch=forbidden)
    assert not journal.read("reserved") and not journal.read("dispatch_intent")
