from __future__ import annotations

import json
import shutil
import sqlite3
import sys
from pathlib import Path

import httpx
import pytest

from core import price_volume_agents as m1
from core import price_volume_model
from core.price_volume_episodes import ResearcherArtifact
from core.price_volume_research import PolicySpec, load_existing_data
from scripts import continuous_research_replay as native

_HTTPX_CLIENT = httpx.AsyncClient


def _catalog(approved):
    return {"data": {"id": approved["model"], "endpoints": [{
        "tag": approved["endpoint"], "name": f"KT | {approved['model_snapshot']}", "provider_name": "KT",
        "supported_parameters": ["max_tokens", "response_format", "structured_outputs", "reasoning"],
        "context_length": approved["input_tokens_per_call"], "max_completion_tokens": 4096,
        "pricing": {"prompt": "0.00000030", "completion": "0.000008"},
    }]}}


@pytest.fixture
def custody_fixture(tmp_path, research_bundle_factory, monkeypatch):
    # The native preflight is real code even when the paid worker is scripted.
    # Never let a fixture use a real network client or environment credential.
    def catalog_only(request):
        assert request.method == "GET" and "authorization" not in request.headers
        return httpx.Response(200, json=_catalog(native.APPROVAL))

    monkeypatch.setattr(
        httpx, "AsyncClient", lambda **kwargs: _HTTPX_CLIENT(**kwargs, transport=httpx.MockTransport(catalog_only)),
    )
    monkeypatch.setattr(price_volume_model, "_openrouter_key", lambda: "fixture-not-a-credential")
    corpus = research_bundle_factory(tmp_path / "synthetic", end="2021-02-05")
    sessions = load_existing_data(corpus)["sessions"]
    quarters = tuple((sessions[i], sessions[i + 1], 2) for i in range(200, 216, 2))
    artifact = tmp_path / "researcher.json"
    agent = ResearcherArtifact.from_agent(m1.BASELINE_AGENT)
    artifact.write_bytes(agent.contents)
    monkeypatch.setattr(native, "CHECKOUT", tmp_path / "simulated-checkout")
    monkeypatch.setattr(native, "_source", lambda: {"commit": "c" * 40, "tree": "d" * 40})
    monkeypatch.setattr(native, "CORPUS", native._hash_inputs(corpus))
    monkeypatch.setattr(native, "QUARTERS", quarters)
    monkeypatch.setattr(native, "WARMUP_SESSIONS", 200)
    monkeypatch.setattr(native, "RESEARCHER", agent.sha256)
    scratch = tmp_path / "scratch"
    scratch.mkdir()

    def prepare(name, output="journal"):
        custody = tmp_path / name
        native.prepare(corpus, custody)
        return custody, native.plan_replay(custody, artifact, output=tmp_path / output)

    return corpus, artifact, scratch, prepare


def _worker_result(request, sequence):
    response = {
        "context_sha256": request["context_sha256"], "evidence_ids": request["evidence_ids"][:1],
        "prediction": {
            "rationale": "Check whether an exit setting affects drawdown.",
            "metric": "max_drawdown", "direction": "decrease", "minimum_effect": 0.01, "prior_verdict": None,
        },
    }
    feedback = request.get("sequential_feedback")
    if feedback:
        response["prediction"]["prior_verdict"] = feedback["hypothesis_outcome"]["verdict"]
        if feedback["evidence_id"] not in response["evidence_ids"]:
            response["evidence_ids"].append(feedback["evidence_id"])
    incumbent = request["incumbent_policy_hash"]
    if request["phase"] == "continuous_probe":
        choices = [n for n in (5, 10, 20) if n != PolicySpec().exit_sessions]
        response.update(parent_policy_hash=incumbent, changes={"exit_sessions": choices[request["probe_slot"] - 1]})
    else:
        response.update(action="KEEP", policy_hash=incumbent)
        assert m1._worker_schema_for_request(request) == m1.CONTINUOUS_DECISION_SCHEMA
    approved = native.APPROVAL
    return {
        "status": "complete", "usage": {"input_tokens": 200, "output_tokens": 20, "cached_input_tokens": 50},
        "provider_cost_usd": "0.001", "route": approved["endpoint"], "provider": "Fixture provider",
        "catalog_attested_snapshot": approved["model_snapshot"], "response_model": approved["model"],
        "provider_response_id": f"fixture-{sequence}", "elapsed_seconds": 1.25, "response": response,
    }


def _run(fixture, output, custody, plan, digest=None):
    _, artifact, scratch, _ = fixture
    return native.run_replay(
        output, custody=custody, artifact=artifact, scratch=scratch,
        approved_plan_sha256=plan["plan_sha256"] if digest is None else digest,
    )


def test_native_plan_rejects_unapproved_source_artifact_and_mutated_bundle(
    custody_fixture, tmp_path, monkeypatch,
):
    _, artifact, _, prepare = custody_fixture
    custody, plan = prepare("prepared")
    output = tmp_path / "journal"
    monkeypatch.setattr(price_volume_model, "invoke_openrouter", lambda *a, **kw: pytest.fail("unexpected dispatch"))
    with pytest.raises(m1.CampaignBlocked, match="separately approved canonical plan"):
        _run(custody_fixture, output, custody, plan, digest="0" * 64)
    with monkeypatch.context() as patch:
        patch.setattr(price_volume_model, "NATIVE_TRANSPORT_POLICY", {
            **price_volume_model.NATIVE_TRANSPORT_POLICY, "trust_env": False,
        })
        patch.setattr(price_volume_model, "prepare_native_openrouter", lambda *a: pytest.fail("unapproved preflight"))
        with pytest.raises(m1.CampaignBlocked, match="separately approved canonical plan"):
            _run(custody_fixture, output, custody, plan)
    with monkeypatch.context() as patch:
        patch.setattr(native, "_source", lambda: {"commit": "0" * 40, "tree": "d" * 40})
        with pytest.raises(m1.CampaignBlocked, match="exact source"):
            _run(custody_fixture, output, custody, plan)
    with monkeypatch.context() as patch:
        patch.setattr(native, "RESEARCHER", "0" * 64)
        with pytest.raises(m1.CampaignBlocked, match="exact accepted M1"):
            _run(custody_fixture, output, custody, plan)
    assert artifact.is_file()
    modified = custody / native.QUARTERS[-1][1] / "prices_provenance.json"
    modified.write_bytes(modified.read_bytes() + b" ")
    with pytest.raises(m1.CampaignBlocked, match="registered prefix files differ"):
        _run(custody_fixture, output, custody, plan)
    assert not output.exists()


def test_paid_approval_cannot_start_a_second_output(custody_fixture, tmp_path, monkeypatch):
    _, _, _, prepare = custody_fixture
    custody, plan = prepare("prepared")
    attempts = []

    def worker(agent, request, **kw):
        attempts.append(request)
        raise KeyboardInterrupt

    monkeypatch.setattr(price_volume_model, "invoke_openrouter", worker)
    with pytest.raises(KeyboardInterrupt):
        _run(custody_fixture, tmp_path / "journal", custody, plan)
    # The first request now has an intent, but an uncertain payment.
    def rejected_worker(*args, **kwargs):
        pytest.fail("duplicate dispatch reached the native worker")

    monkeypatch.setattr(price_volume_model, "invoke_openrouter", rejected_worker)
    with pytest.raises(m1.CampaignBlocked, match="separately approved canonical plan"):
        _run(custody_fixture, tmp_path / "elsewhere", custody, plan)
    assert len(attempts) == 1
    assert not (tmp_path / "elsewhere").exists()
    assert plan["paid_execution"]["output"] == str(tmp_path / "journal")
    _, artifact, scratch, _ = custody_fixture
    alias = tmp_path / "alias"
    alias.symlink_to(tmp_path, target_is_directory=True)
    with pytest.raises(ValueError, match="not an alias"):
        native.plan_replay(custody, artifact, output=alias / "journal")
    with pytest.raises(ValueError, match="not aliases"):
        native.run_replay(
            alias / "journal", custody=custody, artifact=artifact, scratch=scratch,
            approved_plan_sha256=plan["plan_sha256"],
        )


@pytest.mark.parametrize("fault", [
    "lost", "replaced", "corrupt", "wrong-claim", "lost-claim", "lost-claim-dir", "rewound",
])
def test_claim_blocks_compromised_original_journals(custody_fixture, tmp_path, monkeypatch, fault):
    _, _, _, prepare = custody_fixture
    custody, plan = prepare("prepared")
    output = tmp_path / "journal"
    database = output / "events.sqlite3"
    claim = Path(plan["paid_execution"]["claim"]) / "once.jsonl"
    snapshots = []

    def worker(agent, request, **kwargs):
        snapshots.append(database.read_bytes())
        if len(snapshots) == 2:
            raise KeyboardInterrupt
        return _worker_result(request, 1)

    monkeypatch.setattr(price_volume_model, "invoke_openrouter", worker)
    with pytest.raises(KeyboardInterrupt):
        _run(custody_fixture, output, custody, plan)
    with monkeypatch.context() as patch:
        patch.setattr(price_volume_model, "invoke_openrouter", lambda *a, **kw: pytest.fail("paid call retransmitted"))
        if fault == "lost":
            shutil.rmtree(output)
        elif fault == "replaced":
            renamed = database.with_suffix(".old")
            database.rename(renamed)
            shutil.copyfile(renamed, database)
        elif fault == "corrupt":
            database.write_text("not a valid journal")
        elif fault == "wrong-claim":
            header, *marks = claim.read_bytes().splitlines(keepends=True)
            claim.write_bytes(header.replace(plan["plan_sha256"].encode(), b"0" * 64) + b"".join(marks))
        elif fault == "lost-claim":
            claim.unlink()
        elif fault == "lost-claim-dir":
            shutil.rmtree(claim.parent)
        else:
            # In-place rollback retains inode and start nonce but loses an attempted call.
            database.write_bytes(snapshots[0])
        with pytest.raises(m1.CampaignBlocked, match="paid claim|history differ"):
            _run(custody_fixture, output, custody, plan)


def test_interruption_between_paid_claim_and_journal_fails_closed(custody_fixture, tmp_path, monkeypatch):
    _, _, _, prepare = custody_fixture
    custody, plan = prepare("prepared")
    output = tmp_path / "journal"

    def interrupted(*args, **kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(price_volume_model, "invoke_openrouter", lambda *a, **kw: pytest.fail("unexpected dispatch"))
    with monkeypatch.context() as patch:
        patch.setattr(m1, "CampaignJournal", interrupted)
        with pytest.raises(KeyboardInterrupt):
            _run(custody_fixture, output, custody, plan)
    assert Path(plan["paid_execution"]["claim"]).is_dir()
    with pytest.raises(m1.CampaignBlocked, match="paid claim or original journal is missing"):
        _run(custody_fixture, output, custody, plan)
    assert not (output / "events.sqlite3").exists()


def test_second_paid_writer_cannot_enter_the_claim(custody_fixture, tmp_path, monkeypatch):
    _, _, _, prepare = custody_fixture
    custody, plan = prepare("prepared")
    output = tmp_path / "journal"
    attempts = []

    def worker(agent, request, **kwargs):
        attempts.append(request)
        assert len(attempts) == 1
        with pytest.raises(m1.CampaignBlocked, match="another campaign writer"):
            _run(custody_fixture, output, custody, plan)
        raise KeyboardInterrupt

    monkeypatch.setattr(price_volume_model, "invoke_openrouter", worker)
    with pytest.raises(KeyboardInterrupt):
        _run(custody_fixture, output, custody, plan)
    assert len(attempts) == 1


def test_native_run_uses_21_receipts_causal_prefix_and_continuous_account(
    custody_fixture, tmp_path, monkeypatch,
):
    _, _, _, prepare = custody_fixture
    custody, plan = prepare("prepared")
    output = tmp_path / "journal"
    loaded = []
    requests = []
    completed_resume = False

    def load(path):
        if loaded:
            journal = m1.CampaignJournal(output)
            expected_commits = len(native.QUARTERS) - 1 if completed_resume else len(loaded)
            assert len(journal.read("continuous_committed")) == expected_commits
        loaded.append(path.name)
        return load_existing_data(path)

    def worker(agent, request, *, runtime, worker_dir):
        assert runtime["approval"] == plan["approval"]
        assert runtime["reasoning_effort"] == plan["route"]["reasoning_effort"]
        assert worker_dir.startswith(str(custody_fixture[2]))
        assert request["settled_account"]["end"] == loaded[-1]
        if len(loaded) < len(native.QUARTERS):
            next_start, next_cutoff, _ = native.QUARTERS[len(loaded)]
            assert next_start not in str(request) and next_cutoff not in str(request)
        requests.append(request)
        return _worker_result(request, len(requests))

    monkeypatch.setattr(native, "load_existing_data", load)
    monkeypatch.setattr(price_volume_model, "invoke_openrouter", worker)
    result = _run(custody_fixture, output, custody, plan)
    assert result["metering"] == {
        "settled_dispatches": 21, "provider_cost_usd": "0.021", "input_plus_output_tokens": 4620,
    }
    assert result["route_evidence"] == {
        "catalog_attested_snapshot": native.APPROVAL["model_snapshot"],
        "dated_response_model_count": 0, "alias_response_model_count": 21,
    }
    assert [row["choice"]["action"] for row in result["commitments"]] == ["KEEP"] * 7
    assert loaded == [q[1] for q in native.QUARTERS]
    assert plan["final_call_reservation"]["cost_upper_bound_usd"] == "0.3854336"
    assert plan["max_provider_cost_usd"] == "8.0941056"
    assert not (custody_fixture[2] / "unused").exists()
    journal = m1.CampaignJournal(output)
    assert len(journal.read("dispatch_intent")) == len(journal.read("continuous_worker_receipt")) == 21
    claim = Path(plan["paid_execution"]["claim"]) / "once.jsonl"
    claimed = claim.read_bytes()
    assert len(claimed.splitlines()) == 22
    assert [record["payload"]["budget_reservation"] for record in journal.read("dispatch_intent")] == [
        price_volume_model.budget_reservation(native.APPROVAL, prior) for prior in range(21)
    ]
    assert all(row["payload"]["status"] == "measured" for row in journal.read("continuous_probe"))
    for name, account in result["account"].items():
        control = result["fixed_p0"][name]
        assert len(account["daily_equity"]) == 16
        assert account["daily_equity"] == control["daily_equity"]
        assert account["fills"] == control["fills"]
        assert account["last_valuation"]["equity"] == pytest.approx(
            account["last_valuation"]["cash"] + sum(p["market_value"] for p in account["open_positions"])
        )
    loaded.clear()
    completed_resume = True
    monkeypatch.setattr(price_volume_model, "invoke_openrouter", lambda *a, **kw: pytest.fail("settled call retransmitted"))
    assert _run(custody_fixture, output, custody, plan) == result
    assert claim.read_bytes() == claimed
    assert len(journal.read("dispatch_intent")) == 21


@pytest.mark.parametrize("fault", [None, "blank", "oversize", "wrong_verdict", "wrong_evidence"])
def test_native_response_contract_preserves_long_probe_and_unchanged_keep(
    custody_fixture, tmp_path, monkeypatch, fault,
):
    _, _, _, prepare = custody_fixture
    custody, plan = prepare("prepared")
    output = tmp_path / "journal"
    posts = []
    raw = []
    long_rationales = tuple(("Volume gate evidence and testable hypothesis. " * 60)[:n] for n in (2143, 1384))
    approved = native.APPROVAL

    def handle(http_request):
        if http_request.method == "GET":
            return httpx.Response(200, json=_catalog(approved))
        payload = json.loads(http_request.content)
        posts.append(payload)
        request = json.loads(payload["messages"][1]["content"])["request"]
        result = _worker_result(request, len(posts))
        response = result["response"]
        prediction = response["prediction"]
        schema = payload["response_format"]["json_schema"]["schema"]["properties"]
        hypothesis = request["hypothesis_contract"]
        assert schema["prediction"]["properties"]["minimum_effect"] == {"type": "number"}
        assert "8 KiB and 2048 output tokens" in hypothesis["rationale"]
        assert "nonempty list of unique evidence IDs" in hypothesis["feedback"]
        if request["phase"] == "continuous_probe":
            assert "0 only" not in hypothesis["minimum_effect"]
            assert "measured parent" in hypothesis["test"]
            response["changes"] = {"volume_multiplier": 1.0}
            prediction["rationale"] = long_rationales[request["probe_slot"] - 1]
            if fault == "oversize":
                prediction["rationale"] = "x" * m1.MAX_RESPONSE_BYTES
        else:
            assert "0 only if both policy and entry permission stay unchanged" in hypothesis["minimum_effect"]
            assert "continuing the incumbent policy and entry permission" in hypothesis["test"]
            assert "ABSTAIN with a null policy_hash" in request["instruction"]
            prediction.update(rationale="Continue the incumbent without changing entry permission.", minimum_effect=0)
            if fault == "blank":
                prediction["rationale"] = " \n\t"
            elif fault == "wrong_verdict":
                prediction["prior_verdict"] = None
            elif fault == "wrong_evidence":
                response["evidence_ids"].append("window:8:settled")
        raw.append(json.dumps(response))
        return httpx.Response(200, json={
            "id": result["provider_response_id"], "model": approved["model"], "provider": "KT",
            "usage": {"prompt_tokens": 200, "completion_tokens": 600, "cost": 0.001},
            "choices": [{"finish_reason": "stop", "message": {"content": raw[-1]}}],
        })

    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: _HTTPX_CLIENT(**kw, transport=httpx.MockTransport(handle)))
    if fault:
        message = "failed.*no retry" if fault == "oversize" else "invalid continuous choice"
        with pytest.raises(m1.CampaignBlocked, match=message):
            _run(custody_fixture, output, custody, plan)
        log = m1.CampaignJournal(output)
        expected = 1 if fault == "oversize" else 3
        assert len(posts) == len(log.read("dispatch_intent")) == expected
        assert not log.read("continuous_committed")
        assert len(log.read("continuous_settled")) == 1
        if fault == "oversize":
            assert log.read("worker_settled")[0]["payload"]["result"]["status"] == "response_too_large"
        else:
            reason = log.read("continuous_blocked_choice")[0]["payload"]["reason"]
            assert {"blank": "nonblank", "wrong_verdict": "prior hypothesis verdict",
                    "wrong_evidence": "outside the revealed"}[fault] in reason
        return

    result = _run(custody_fixture, output, custody, plan)
    log = m1.CampaignJournal(output)
    assert len(posts) == len(log.read("continuous_worker_receipt")) == 21
    probes = [event["payload"] for event in log.read("continuous_probe")]
    assert [probe["status"] for probe in probes] == ["measured", "duplicate"] * 7
    assert probes[0]["change"] == {"field": "volume_multiplier", "from": 1.5, "to": 1.0}
    assert probes[0]["prediction"]["rationale"] == long_rationales[0]
    assert probes[0]["policy_hash"] == probes[1]["policy_hash"]
    for event, content in zip(log.read("worker_settled"), raw, strict=True):
        settled = event["payload"]["result"]
        assert settled["response_text"] == content
        assert settled["response"] == json.loads(content)
    assert [row["choice"]["action"] for row in result["commitments"]] == ["KEEP"] * 7
    assert all(row["choice"]["prediction"]["minimum_effect"] == 0 for row in result["commitments"])
    assert [row["previous_prediction_outcome"] for row in result["settlements"][1:]] == [
        {"verdict": "inconclusive", "signed_effects": {}, "reason": "unchanged_action"},
    ] * 7


def test_different_future_prefix_does_not_change_prior_native_requests(custody_fixture, tmp_path, monkeypatch):
    corpus, artifact, _, prepare = custody_fixture
    # Exercise packet packing near the maximum researcher and prediction sizes.
    agent = ResearcherArtifact.from_agent({**m1.BASELINE_AGENT, "research_notes": "x" * 5500})
    artifact.write_bytes(agent.contents)
    monkeypatch.setattr(native, "RESEARCHER", agent.sha256)
    before, plan_a = prepare("before", "output-a")
    last = native.QUARTERS[-1][1]
    with sqlite3.connect(corpus / "pit_bundle.sqlite3") as connection:
        connection.execute("update price set volume=volume+123 where trade_date=? and ticker='AAA'", (last,))
    manifest = corpus / "bundle_manifest.json"
    manifest.write_bytes(m1.canonical_json_bytes({
        **native.json.loads(manifest.read_bytes()), "bundle_sha256": m1.file_hash(corpus / "pit_bundle.sqlite3"),
    }))
    monkeypatch.setattr(native, "CORPUS", native._hash_inputs(corpus))
    after, plan_b = prepare("after", "output-b")
    # Rebuild the previous approved plan with its own exact lock.
    requests = []
    truncated = []
    rationale = "Fixture rationale " + "調" * 1200

    # Inspect the actual strict-schema HTTP wire envelope, still fully offline.
    import httpx

    approved = native.APPROVAL

    def handle(http_request):
        if http_request.method == "GET":
            return httpx.Response(200, json={"data": {"id": approved["model"], "endpoints": [{
                "tag": approved["endpoint"], "name": f"KT | {approved['model_snapshot']}", "provider_name": "KT",
                "supported_parameters": ["max_tokens", "response_format", "structured_outputs", "reasoning"],
                "context_length": approved["input_tokens_per_call"], "max_completion_tokens": 4096,
                "pricing": {"prompt": "0.00000030", "completion": "0.000008"},
            }]}})
        payload = json.loads(http_request.content)
        requests.append(http_request.content)
        envelope = json.loads(payload["messages"][1]["content"])
        request = envelope["request"]
        assert len(m1.canonical_json_bytes(envelope)) <= m1.MAX_REQUEST_BYTES
        for arm in ("portfolio", "fixed_p0"):
            for scenario in ("base", "stress"):
                assert "mean_close_exposure" in request["settled_account"][arm][scenario]["diagnostics"]
        if request["turn"] > 0:
            prior = request["prior_decisions"][-1]
            assert prior["outcome_evidence_id"] == request["settled_account"]["evidence_id"]
            assert prior["hypothesis_outcome"] == request["settled_account"]["previous_prediction_outcome"]
        feedback = request["sequential_feedback"]
        schema = payload["response_format"]["json_schema"]["schema"]["properties"]
        assert schema["prediction"]["properties"]["prior_verdict"]["enum"] == [
            None if feedback is None else feedback["hypothesis_outcome"]["verdict"]
        ]
        if feedback:
            assert feedback["evidence_id"] in schema["evidence_ids"]["items"]["enum"]
        if request["probes"]:
            measured = request["probes"][0]
            assert measured["change"]["field"] == "exit_sessions"
            assert measured["prediction"]["metric"] == "max_drawdown"
            assert "buy_fills" in measured["metrics"]["base"]["diagnostics"]
        truncated.extend(
            entry for entry in (*request["prior_decisions"], *request["probes"]) if entry.get("rationale_truncated")
        )
        response = _worker_result(request, len(requests))
        response["response"]["prediction"]["rationale"] = rationale
        return httpx.Response(200, json={
            "id": response["provider_response_id"], "model": approved["model"], "provider": "KT",
            "usage": {"prompt_tokens": 200, "completion_tokens": 20, "cost": 0.001},
            "choices": [{"finish_reason": "stop", "message": {"content": json.dumps(response["response"], ensure_ascii=False)}}],
        })

    client = _HTTPX_CLIENT
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kwargs: client(**kwargs, transport=httpx.MockTransport(handle)))
    monkeypatch.setattr(price_volume_model, "_openrouter_key", lambda: "fixture-not-a-credential")
    with monkeypatch.context() as patch:
        patch.setattr(native, "CORPUS", plan_a["custody"]["corpus"])
        first = _run(custody_fixture, tmp_path / "output-a", before, plan_a)
    prior = list(requests)
    requests.clear()
    second = _run(custody_fixture, tmp_path / "output-b", after, plan_b)
    assert len(prior) == len(requests) == 21
    assert truncated and all(len(row["prediction"]["rationale"].encode()) <= 256 for row in truncated)
    for label in ("output-a", "output-b"):
        journal = m1.CampaignJournal(tmp_path / label)
        assert all(
            event["payload"]["result"]["response"]["prediction"]["rationale"] == rationale
            for event in journal.read("worker_settled")
        )
    assert prior == requests and first["commitments"] == second["commitments"]
    assert first["settlements"][:-1] == second["settlements"][:-1]
    assert first["settlements"][-1]["input_prefix_sha256"] != second["settlements"][-1]["input_prefix_sha256"]


@pytest.mark.parametrize(("fault", "message", "expected"), [
    ("route", "mismatched", 1), ("cost", "exceeds", 1), ("usage", "unknown or invalid", 1),
    ("time", "exceeds", 1), ("duplicate", "duplicate native", 2), ("uncertain", "never redispatch", 1),
])
def test_native_blocks_bad_receipts_and_never_retries(
    custody_fixture, tmp_path, monkeypatch, fault, message, expected,
):
    _, _, _, prepare = custody_fixture
    custody, plan = prepare("prepared")
    output = tmp_path / "journal"
    attempted = []

    def worker(agent, request, **kw):
        attempted.append(request)
        result = _worker_result(request, len(attempted))
        if fault == "uncertain":
            raise KeyboardInterrupt
        result.update({
            "route": {"route": "other/route"}, "cost": {"provider_cost_usd": "0.3854337"},
            "usage": {"usage": None}, "time": {"elapsed_seconds": 90.01},
            "duplicate": {"provider_response_id": "reused"},
        }[fault])
        return result

    monkeypatch.setattr(price_volume_model, "invoke_openrouter", worker)
    if fault == "uncertain":
        with pytest.raises(KeyboardInterrupt):
            _run(custody_fixture, output, custody, plan)
    else:
        with pytest.raises(m1.CampaignBlocked, match=message):
            _run(custody_fixture, output, custody, plan)
    monkeypatch.setattr(price_volume_model, "invoke_openrouter", lambda *a, **kw: pytest.fail("blocked call retransmitted"))
    error_type = m1.UncertainDispatch if fault == "uncertain" else m1.CampaignBlocked
    with pytest.raises(error_type, match=message):
        _run(custody_fixture, output, custody, plan)
    journal = m1.CampaignJournal(output)
    assert len(attempted) == len(journal.read("dispatch_intent")) == expected
    assert not journal.read("continuous_committed")


@pytest.mark.parametrize(("fault", "status", "methods"), [
    (None, "complete", ["GET", "POST"]),
    ("alias", "complete", ["GET", "POST"]),
    ("catalog", "worker_failed", ["GET"]),
    ("response", "worker_failed", ["GET", "POST"]),
])
def test_native_transport_pins_route_without_live_network(tmp_path, monkeypatch, fault, status, methods):
    import httpx

    approved = native.APPROVAL
    model, snapshot, route = (approved[key] for key in ("model", "model_snapshot", "endpoint"))
    seen = []

    def handle(request):
        seen.append(request.method)
        if request.method == "GET":
            assert str(request.url) == f"https://openrouter.ai/api/v1/models/{model}/endpoints"
            assert "authorization" not in request.headers
            return httpx.Response(200, json={"data": {"id": model, "endpoints": [{
                "tag": route, "name": f"KT | {snapshot if fault != 'catalog' else model}", "provider_name": "KT",
                "supported_parameters": ["max_tokens", "response_format", "structured_outputs", "reasoning"],
                "context_length": approved["input_tokens_per_call"], "max_completion_tokens": 4096,
                "pricing": {"prompt": "0.00000030", "completion": "0.000008"},
            }]}})
        assert str(request.url) == "https://openrouter.ai/api/v1/chat/completions"
        assert request.headers["authorization"] == "Bearer fixture-not-a-credential"
        payload = json.loads(request.content)
        assert payload["model"] == model and payload["provider"]["only"] == [route]
        assert not payload["provider"]["allow_fallbacks"] and payload["provider"]["require_parameters"]
        assert payload["provider"]["max_price"] == {"prompt": 0.35, "completion": 9.0, "request": 0}
        assert payload["reasoning"] == {"effort": "medium", "exclude": True}
        assert payload["max_tokens"] == approved["output_tokens_per_call"]
        assert not payload["tools"] and not payload["plugins"]
        return httpx.Response(200, json={
            "id": "fixture", "model": model if fault == "alias" else snapshot, "provider": "Other" if fault == "response" else "KT",
            "usage": {"prompt_tokens": 200, "completion_tokens": 20, "cost": 0.001},
            "choices": [{"finish_reason": "stop", "message": {"content": '{"action":"KEEP"}'}}],
        })

    client = _HTTPX_CLIENT

    def stub_client(**kwargs):
        assert kwargs["trust_env"] is True and kwargs["verify"] is True
        assert kwargs["follow_redirects"] is False
        assert kwargs["base_url"] == "https://openrouter.ai/api/v1/"
        assert "proxy" not in kwargs and "proxies" not in kwargs
        return client(**kwargs, transport=httpx.MockTransport(handle))

    monkeypatch.setattr(httpx, "AsyncClient", stub_client)
    monkeypatch.setattr(price_volume_model, "_openrouter_key", lambda: "fixture-not-a-credential")

    binding = _native_binding()

    def invoke(prepared):
        return price_volume_model.invoke_openrouter(
            binding["agent"], binding["request"], runtime=_native_runtime(prepared, binding, approved),
            worker_dir=tmp_path,
        )

    # The native worker cannot generate without a fresh attestation.
    assert invoke(None)["stage"] == "pre_post" and not seen
    if fault == "catalog":
        with pytest.raises(m1.CampaignBlocked, match="stage=catalog method=GET"):
            with price_volume_model.prepare_native_openrouter(approved, **binding):
                pytest.fail("invalid catalog reached generation")
        assert seen == methods
        return
    with price_volume_model.prepare_native_openrouter(approved, **binding) as prepared:
        result = invoke(prepared)
        assert invoke(prepared)["stage"] == "pre_post"  # never retransmit on a reused attestation
    assert result["status"] == status and seen == methods
    if status == "complete":
        assert result["response_model"] == (model if fault == "alias" else snapshot)
        assert result["provider_response_id"] == "fixture" and result["provider_cost_usd"] == "0.001"
        assert (result["route"], result["catalog_attested_snapshot"], result["provider"]) == (route, snapshot, "KT")


@pytest.mark.parametrize("fault", [
    "missing_key", "catalog_connect", "bad_price", "catalog_redirect",
    "request_fee_positive", "request_fee_negative", "request_fee_invalid",
    "request_fee_nonfinite", "request_fee_null", "request_fee_bool",
    "request_fee_underscore", "request_fee_tiny_numeric", "request_fee_whitespace", "post_connect",
    *(
        f"token_{side}_{fault}" for side in ("prompt", "completion")
        for fault in ("false", "null", "underscore", "negative", "nonfinite", "overround", "overround_raw")
    ),
    "success", "success_zero_fee", "success_numeric_zero_fee", "success_at_token_cap", "success_raw_token_cap",
])
def test_managed_catalog_precedes_intent_and_post(custody_fixture, tmp_path, monkeypatch, fault):
    import httpx

    _, _, _, prepare = custody_fixture
    custody, plan = prepare("prepared")
    output = tmp_path / "journal"
    claim = Path(plan["paid_execution"]["claim"]) / "once.jsonl"
    approved = native.APPROVAL
    methods = []
    clients = []
    actual_client = _HTTPX_CLIENT
    assert plan["transport_policy"] == {
        "base_url": "https://openrouter.ai/api/v1/", "trust_env": True, "verify": True, "follow_redirects": False,
    }

    def client(**kwargs):
        # The platform's approved environment-aware route works; direct does not.
        managed = kwargs.get("trust_env", True)
        local_methods = []
        clients.append(local_methods)

        def handle(request):
            methods.append(request.method)
            local_methods.append(request.method)
            journal = m1.CampaignJournal(output)
            if not managed:
                raise httpx.ConnectError("direct egress unavailable", request=request)
            if request.method == "GET":
                assert kwargs["verify"] is True and kwargs["follow_redirects"] is False
                assert "proxy" not in kwargs and "proxies" not in kwargs
                assert "authorization" not in request.headers
                assert len(journal.read("dispatch_intent")) == (len(methods) - 1) // 2
                assert len(journal.read("reserved")) == (len(methods) - 1) // 2
                assert len(claim.read_bytes().splitlines()) == (len(methods) - 1) // 2 + 1
                if fault == "catalog_connect":
                    raise httpx.ConnectError("sensitive fixture detail", request=request)
                if fault == "catalog_redirect":
                    return httpx.Response(302, headers={"location": "https://unauthorized.invalid/"})
                catalog = _catalog(approved)
                if fault == "bad_price":
                    catalog["data"]["endpoints"][0]["pricing"]["prompt"] = "0.000001"
                pricing = catalog["data"]["endpoints"][0]["pricing"]
                caps = {"prompt": "0.00000035", "completion": "0.000009"}
                if fault.startswith("token_"):
                    _, side, problem = fault.split("_", 2)
                    overage = caps[side] + "0" * 30 + "1"
                    if problem == "overround_raw":
                        pricing[side] = "overcap-placeholder"
                        return httpx.Response(
                            200, content=json.dumps(catalog).replace('"overcap-placeholder"', overage),
                        )
                    pricing[side] = {
                        "false": False, "null": None, "underscore": "0_0", "negative": "-0.00000000001",
                        "nonfinite": "NaN", "overround": overage,
                    }[problem]
                if fault == "success_at_token_cap":
                    pricing.update(caps)
                if fault == "success_raw_token_cap":
                    pricing.update(prompt="prompt-cap-placeholder", completion="completion-cap-placeholder")
                    return httpx.Response(
                        200, content=json.dumps(catalog)
                        .replace('"prompt-cap-placeholder"', caps["prompt"])
                        .replace('"completion-cap-placeholder"', caps["completion"]),
                    )
                request_fees = {
                    "request_fee_positive": "0.001", "request_fee_negative": "-0.001",
                    "request_fee_invalid": "not-numeric", "request_fee_nonfinite": "NaN",
                    "request_fee_null": None, "request_fee_bool": False, "success_zero_fee": "0",
                    "request_fee_underscore": "0_0", "request_fee_whitespace": " 0 ",
                    "success_numeric_zero_fee": 0.0,
                }
                if fault == "request_fee_tiny_numeric":
                    catalog["data"]["endpoints"][0]["pricing"]["request"] = "tiny-fee-placeholder"
                    return httpx.Response(
                        200, content=json.dumps(catalog).replace('"tiny-fee-placeholder"', "1e-999"),
                    )
                if fault in request_fees:
                    catalog["data"]["endpoints"][0]["pricing"]["request"] = request_fees[fault]
                return httpx.Response(200, json=catalog)
            assert request.method == "POST" and local_methods == ["GET", "POST"]
            assert len(journal.read("dispatch_intent")) == len(methods) // 2
            assert len(claim.read_bytes().splitlines()) == len(methods) // 2 + 1
            if fault == "post_connect":
                raise httpx.ConnectError("sensitive fixture detail", request=request)
            envelope = json.loads(json.loads(request.content)["messages"][1]["content"])
            result = _worker_result(envelope["request"], len(methods) // 2)
            return httpx.Response(200, json={
                "id": result["provider_response_id"], "model": approved["model"], "provider": "KT",
                "usage": {"prompt_tokens": 200, "completion_tokens": 20, "cost": 0.001},
                "choices": [{"finish_reason": "stop", "message": {"content": json.dumps(result["response"])}}],
            })

        return actual_client(**kwargs, transport=httpx.MockTransport(handle))

    monkeypatch.setattr(httpx, "AsyncClient", client)

    def key():
        if fault == "missing_key":
            raise ValueError("sensitive fixture detail")
        return "fixture-not-a-credential"

    monkeypatch.setattr(price_volume_model, "_openrouter_key", key)
    if fault in ("success", "success_zero_fee", "success_numeric_zero_fee", "success_at_token_cap",
                 "success_raw_token_cap"):
        assert _run(custody_fixture, output, custody, plan)["metering"]["settled_dispatches"] == 21
        assert methods == ["GET", "POST"] * 21 and clients == [["GET", "POST"]] * 21
    else:
        with pytest.raises(m1.CampaignBlocked) as exc:
            _run(custody_fixture, output, custody, plan)
        journal = m1.CampaignJournal(output)
        if fault in ("missing_key", "catalog_connect", "bad_price", "catalog_redirect") or fault.startswith(("request_fee_", "token_")):
            assert methods == ([] if fault == "missing_key" else ["GET"])
            assert "preflight stage=" in str(exc.value) and "sensitive fixture detail" not in str(exc.value)
            assert not journal.read("dispatch_intent") and not journal.read("reserved")
            assert not journal.read("worker_settled") and len(claim.read_bytes().splitlines()) == 1
        else:
            assert methods == ["GET", "POST"] and len(journal.read("dispatch_intent")) == 1
            assert len(claim.read_bytes().splitlines()) == 2
            failure = journal.read("worker_settled")[0]["payload"]["result"]
            assert failure["stage"] == "generation" and failure["http_method"] == "POST"
            assert failure["error_type"] == "ConnectError" and failure["usage"] is None
            assert "sensitive fixture detail" not in json.dumps(failure)
            with pytest.raises(m1.CampaignBlocked):
                _run(custody_fixture, output, custody, plan)
            assert methods == ["GET", "POST"]


def _native_binding():
    return {
        "agent": m1.BASELINE_AGENT, "request": {"phase": "continuous_commit", "turn": 0},
        "call_id": "window:0:choice", "source": {"commit": "c" * 40, "tree": "d" * 40},
        "plan_sha256": "e" * 64, "reasoning_effort": "medium",
    }


def _native_runtime(prepared, binding, approval=native.APPROVAL):
    return {
        "approval": approval, "native_transport": prepared, "reasoning_effort": binding["reasoning_effort"],
        "native_call_id": binding["call_id"], "native_source": binding["source"],
        "native_plan_sha256": binding["plan_sha256"],
    }


def test_native_attestation_rejects_swapped_dispatch_context(tmp_path, monkeypatch):
    methods = []

    def handle(request):
        methods.append(request.method)
        if request.method == "GET":
            return httpx.Response(200, json=_catalog(native.APPROVAL))
        return httpx.Response(200, json={
            "id": "fixture", "model": native.APPROVAL["model"], "provider": "KT",
            "usage": {"prompt_tokens": 200, "completion_tokens": 20, "cost": 0.001},
            "choices": [{"finish_reason": "stop", "message": {"content": '{"action":"KEEP"}'}}],
        })

    monkeypatch.setattr(
        httpx, "AsyncClient", lambda **kwargs: _HTTPX_CLIENT(**kwargs, transport=httpx.MockTransport(handle)),
    )
    monkeypatch.setattr(price_volume_model, "_openrouter_key", lambda: "fixture-not-a-credential")
    intended = _native_binding()
    with price_volume_model.prepare_native_openrouter(native.APPROVAL, **intended) as prepared:
        def invoke(binding):
            return price_volume_model.invoke_openrouter(
                binding["agent"], binding["request"], runtime=_native_runtime(prepared, binding),
                worker_dir=tmp_path,
            )

        for field, value in (
            ("request", {**intended["request"], "turn": 1}),
            ("request", {**intended["request"], "phase": "research"}),
            ("request", {"turn": 0}),
            ("request", {"phase": ["continuous_commit"]}),
            ("agent", {**intended["agent"], "instruction": "different agent"}),
            ("call_id", "window:1:choice"),
            ("source", {"commit": "a" * 40, "tree": "b" * 40}),
            ("plan_sha256", "f" * 64),
            ("reasoning_effort", "high"),
        ):
            result = invoke({**intended, field: value})
            assert result.get("stage") == "pre_post" and result.get("error_type") == "ValueError"
            assert methods == ["GET"]
        assert invoke(intended)["status"] == "complete"
        assert invoke(intended)["stage"] == "pre_post"
    assert methods == ["GET", "POST"]
    # An authentic historical runtime (no native markers) still follows its
    # established catalog/POST route. Only an inconsistent native lane blocks.
    legacy = price_volume_model.invoke_openrouter(
        m1.BASELINE_AGENT, {"phase": "research"},
        runtime={"approval": native.APPROVAL, "reasoning_effort": "medium"}, worker_dir=tmp_path,
    )
    assert legacy["status"] == "complete" and methods == ["GET", "POST", "GET", "POST"]


def test_native_unusable_attestation_never_posts(tmp_path, monkeypatch):
    methods = []

    def catalog_only(request):
        methods.append(request.method)
        assert request.method == "GET"
        return httpx.Response(200, json=_catalog(native.APPROVAL))

    monkeypatch.setattr(
        httpx, "AsyncClient", lambda **kwargs: _HTTPX_CLIENT(**kwargs, transport=httpx.MockTransport(catalog_only)),
    )
    monkeypatch.setattr(price_volume_model, "_openrouter_key", lambda: "fixture-not-a-credential")
    binding = _native_binding()
    with price_volume_model.prepare_native_openrouter(native.APPROVAL, **binding) as prepared:
        result = price_volume_model.invoke_openrouter(
            binding["agent"], binding["request"],
            runtime=_native_runtime(prepared, binding, {**native.APPROVAL, "total_usd": "9"}), worker_dir=tmp_path,
        )
        assert result["stage"] == "pre_post" and result["error_type"] == "ValueError"
        prepared.started -= native.APPROVAL["seconds_per_call"]
        result = price_volume_model.invoke_openrouter(
            binding["agent"], binding["request"],
            runtime=_native_runtime(prepared, binding), worker_dir=tmp_path,
        )
        assert result["stage"] == "pre_post" and result["status"] == "timeout"
    assert methods == ["GET"]


def test_tight_budget_stops_before_call_22_or_approval_of_20_only():
    with pytest.raises(m1.CampaignBlocked, match="cannot reserve"):
        price_volume_model.budget_reservation(native.APPROVAL, 21)
    with pytest.raises(m1.CampaignBlocked, match="cannot reserve"):
        price_volume_model.budget_reservation({**native.APPROVAL, "total_worker_seconds": 1800}, 20)


def _cli(monkeypatch, capsysbinary, *args):
    monkeypatch.setattr(sys, "argv", ["continuous_research_replay", *map(str, args)])
    native.main()
    return json.loads(capsysbinary.readouterr().out)


def _optional_cli_args(custody, fixture, tmp_path):
    return ("--custody", custody, "--researcher", fixture[1], "--output", tmp_path / "journal")


def _optional_transport(monkeypatch, output, respond):
    calls = []

    def handle(request):
        calls.append(request.method)
        if request.method == "GET":
            assert "authorization" not in request.headers
            return httpx.Response(200, json=_catalog(native.APPROVAL))
        assert request.method == "POST" and calls[-2:] == ["GET", "POST"]
        assert request.headers["authorization"] == "Bearer fixture-not-a-credential"
        assert len(m1.CampaignJournal(output).read("dispatch_intent")) == calls.count("POST")
        assert len(output.with_name(f".{output.name}.rsi-204-claim").joinpath("once.jsonl")
                   .read_bytes().splitlines()) == calls.count("POST") + 1
        payload = json.loads(request.content)
        assert payload["model"] == native.APPROVAL["model"]
        assert payload["provider"] == {
            "only": [native.APPROVAL["endpoint"]], "allow_fallbacks": False,
            "require_parameters": True, "max_price": {"prompt": 0.35, "completion": 9, "request": 0},
        }
        packet = json.loads(payload["messages"][1]["content"])["request"]
        envelope = payload["response_format"]["json_schema"]
        assert envelope["strict"] is True
        schema = envelope["schema"]
        assert schema["type"] == "object" and schema["additionalProperties"] is False
        fields = schema["properties"]
        assert fields["context_sha256"]["enum"] == [packet["context_sha256"]]
        assert fields["evidence_ids"]["items"]["enum"] == packet["evidence_ids"]
        assert fields["prediction"]["properties"]["prior_verdict"]["enum"] == [
            packet["sequential_feedback"]["hypothesis_outcome"]["verdict"] if packet["sequential_feedback"] else None
        ]
        if packet["phase"] == m1.CONTINUOUS_NATIVE_OPTIONAL_PHASE:
            assert set(schema["required"]) == {"context_sha256", "evidence_ids", "prediction", "decision"}
            probe, commit = fields["decision"]["anyOf"]
            assert probe["additionalProperties"] is commit["additionalProperties"] is False
            assert set(probe["required"]) == {"action", "parent_policy_hash", "changes", "decision_impact"}
            assert probe["properties"]["parent_policy_hash"]["enum"] == packet["allowed_parent_policy_hashes"]
            assert probe["properties"]["action"]["enum"] == ["PROBE"]
            assert set(commit["required"]) == {"action", "policy_hash"}
            assert commit["properties"]["action"]["enum"] == ["KEEP", "ADOPT", "ABSTAIN"]
        else:
            assert packet["phase"] == "continuous_commit" and packet["remaining_probe_attempts"] == 0
            assert set(schema["required"]) == set(m1.CONTINUOUS_DECISION_SCHEMA["required"])
            assert fields["action"]["enum"] == ["KEEP", "ADOPT", "ABSTAIN"]
        response = respond(packet)
        content = response if isinstance(response, str) else json.dumps(response)
        return httpx.Response(200, json={
            "id": f"fixture-{calls.count('POST')}", "model": native.APPROVAL["model_snapshot"], "provider": "KT",
            "usage": {"prompt_tokens": 200, "completion_tokens": 20, "cost": 0.001},
            "choices": [{"finish_reason": "stop", "message": {"content": content}}],
        })

    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: _HTTPX_CLIENT(**kw, transport=httpx.MockTransport(handle)))
    return calls


def _optional_response(packet, action, *, impact="If drawdown improves, consider adopting this policy."):
    current = packet["incumbent_policy_hash"]
    decision = {"action": action, "policy_hash": current if action == "KEEP" else None}
    evidence = packet["evidence_ids"][:1]
    threshold = 0.01
    feedback = packet["sequential_feedback"]
    if feedback and feedback["evidence_id"] not in evidence:
        evidence.append(feedback["evidence_id"])
    if action == "KEEP" and packet["incumbent_entries_enabled"]:
        threshold = 0
    if action == "PROBE":
        decision = {
            "action": action, "parent_policy_hash": current, "changes": {"exit_sessions": 5},
            "decision_impact": impact,
        }
    if action == "ADOPT":
        eligible = next(row for row in packet["probes"] if row.get("eligible"))
        decision["policy_hash"] = eligible["policy_hash"]
        if eligible["evidence_id"] not in evidence:
            evidence.append(eligible["evidence_id"])
    shared = {
        "context_sha256": packet["context_sha256"], "evidence_ids": evidence,
        "prediction": {
            "rationale": "Check drawdown relative to the reference (方向 🌱).",
            "metric": "max_drawdown", "direction": "decrease", "minimum_effect": threshold,
            "prior_verdict": feedback["hypothesis_outcome"]["verdict"] if feedback else None,
        },
    }
    return {**shared, "decision": decision} if packet["phase"] == m1.CONTINUOUS_NATIVE_OPTIONAL_PHASE else {
        **shared, **decision,
    }


def _set_active_optional_fixture(fixture, market_factory, monkeypatch):
    corpus = fixture[0]
    data = market_factory(
        sessions=251, close_overrides={("AAA", 192): 15, ("AAA", 199): 22, ("BBB", 200): 43,
                                       ("AAA", 201): 18, ("AAA", 206): 16.5},
        volume_overrides={("AAA", 199): 1800, ("BBB", 200): 1800},
    )
    db = corpus / "pit_bundle.sqlite3"
    with sqlite3.connect(db) as connection:
        connection.executemany(
            "UPDATE price SET open=?, high=?, low=?, close=?, volume=? WHERE ticker=? AND trade_date=?",
            ((row.open, row.high, row.low, row.close, row.volume, row.ticker, row.date)
             for row in data["bars"].itertuples(index=False)),
        )
    manifest = corpus / "bundle_manifest.json"
    manifest.write_text(json.dumps({**json.loads(manifest.read_text()), "bundle_sha256": m1.file_hash(db)}))
    sessions = data["sessions"]
    monkeypatch.setattr(native, "CORPUS", native._hash_inputs(corpus))
    monkeypatch.setattr(native, "QUARTERS", (
        (sessions[200], sessions[205], 6), *((sessions[i], sessions[i + 1], 2) for i in range(206, 220, 2)),
    ))


@pytest.mark.parametrize(("route", "dispatches"), [("stop", 7), ("adopt", 8), ("cap", 21)])
def test_optional_native_cli_uses_locked_transport_and_replays_receipts(
    custody_fixture, price_volume_market_factory, tmp_path, monkeypatch, capsysbinary, route, dispatches,
):
    if route == "adopt":
        _set_active_optional_fixture(custody_fixture, price_volume_market_factory, monkeypatch)
    if route == "cap":
        agent = ResearcherArtifact.from_agent({**m1.BASELINE_AGENT, "research_notes": "x" * 5500})
        custody_fixture[1].write_bytes(agent.contents)
        monkeypatch.setattr(native, "RESEARCHER", agent.sha256)
    custody, fixed_plan = custody_fixture[3]("prepared")
    output = tmp_path / "journal"
    args = _optional_cli_args(custody, custody_fixture, tmp_path)
    packets = []

    def respond(packet):
        packets.append(packet)
        turn, slot = packet["turn"], packet["probe_slot"]
        matched = packet["settled_account"].get("matched_entry_feedback")
        if turn == 0:
            assert matched is None
        else:
            assert matched["policy_hash"] == packet["incumbent_policy_hash"]
            assert matched["factual_entries_enabled"] == packet["incumbent_entries_enabled"]
            assert set(matched["entries_on"]) == set(matched["entries_off"]) == {"base", "stress"}
        assert "continuing the same incumbent next window" in packet["hypothesis_contract"]["test"]
        if slot is not None:
            assert packet["remaining_probe_attempts"] == 3 - slot
            assert "measured parent on the settled window" in packet["hypothesis_contract"]["test"]
        if route == "adopt" and turn == 0:
            return _optional_response(packet, "PROBE" if slot == 1 else "ADOPT")
        if route == "cap" and slot is not None:
            response = _optional_response(packet, "PROBE", impact="" if turn == 0 and slot == 1 else "Test it.")
            response["prediction"]["rationale"] += " 調" * 1000
            return response
        return _optional_response(packet, "ABSTAIN" if route == "stop" and turn < 2 else "KEEP")

    calls = _optional_transport(monkeypatch, output, respond)
    plan = _cli(monkeypatch, capsysbinary, "plan", *args, "--optional-probes")
    assert _cli(monkeypatch, capsysbinary, "plan", *args) == json.loads(m1.canonical_json_bytes(fixed_plan))
    assert plan["mode"] == native.continuous.NATIVE_OPTIONAL_MODE
    assert plan["max_dispatches"] == fixed_plan["max_dispatches"] == 21
    assert plan["max_probe_attempts_per_decision"] == fixed_plan["probes_per_decision"] == 2
    assert plan["max_provider_cost_usd"] == fixed_plan["max_provider_cost_usd"] == "8.0941056"
    assert plan["final_call_reservation"] == fixed_plan["final_call_reservation"]
    assert plan["plan_sha256"] != fixed_plan["plan_sha256"]
    assert not calls and not output.exists()
    run = ("run", *args, "--scratch", custody_fixture[2], "--approved-plan-sha256")
    for digest, flags in ((fixed_plan["plan_sha256"], ("--optional-probes",)), (plan["plan_sha256"], ())):
        with pytest.raises(m1.CampaignBlocked, match="separately approved canonical plan"):
            _cli(monkeypatch, capsysbinary, *run, digest, *flags)
    assert not calls and not output.exists()
    result = _cli(monkeypatch, capsysbinary, *run, plan["plan_sha256"], "--optional-probes")
    assert result["metering"] == {
        "settled_dispatches": dispatches, "provider_cost_usd": f"0.{dispatches:03}",
        "input_plus_output_tokens": 220 * dispatches,
    }
    assert result["route_evidence"]["dated_response_model_count"] == dispatches
    assert calls == ["GET", "POST"] * dispatches
    assert len(result["settlements"]) == 8 and len(result["commitments"]) == 7
    assert all("方向 🌱" in row["choice"]["prediction"]["rationale"] for row in result["commitments"])
    journal = m1.CampaignJournal(output)
    for kind in ("reserved", "dispatch_intent", "worker_settled", "continuous_worker_receipt"):
        assert len(journal.read(kind)) == dispatches
    assert [event["payload"]["budget_reservation"] for event in journal.read("dispatch_intent")] == [
        price_volume_model.budget_reservation(native.APPROVAL, i) for i in range(dispatches)
    ]
    assert all("decision" in event["payload"]["result"]["response"] for event, packet in zip(
        journal.read("worker_settled"), packets, strict=True,
    ) if packet["probe_slot"] is not None)
    probes = [row["payload"] for row in journal.read("continuous_probe")]
    if route == "stop":
        assert not probes
        assert [row["choice"]["action"] for row in result["commitments"]] == ["ABSTAIN", "ABSTAIN", *["KEEP"] * 5]
        assert result["settlements"][2]["previous_prediction_outcome"]["reason"] == "unchanged_action"
    elif route == "adopt":
        assert len(probes) == 1 and probes[0]["eligible"]
        assert result["commitments"][0]["choice"]["action"] == "ADOPT"
        assert "decision" not in result["commitments"][0]["choice"]
    else:
        assert [row["status"] for row in probes] == ["invalid", "measured"] + ["measured", "duplicate"] * 6
        assert all("metrics" not in row for row in probes if row["status"] != "measured")
        assert [row["choice"]["action"] for row in result["commitments"]] == ["KEEP"] * 7
        assert any(packet.get("omitted_older_decisions") == 1 for packet in packets)
        assert any(probe.get("rationale_truncated") for packet in packets for probe in packet["probes"])
    # An existing claim cannot be repurposed with the other mode. Completed
    # replay of the correct mode must reuse each original settlement.
    with pytest.raises(m1.CampaignBlocked, match="claim does not match the approved digest"):
        _cli(monkeypatch, capsysbinary, *run, fixed_plan["plan_sha256"])
    assert _cli(monkeypatch, capsysbinary, *run, plan["plan_sha256"], "--optional-probes") == result
    assert calls == ["GET", "POST"] * dispatches


def test_native_duplicate_scope_is_current_settled_window(
    custody_fixture, tmp_path, monkeypatch, capsysbinary,
):
    custody, _ = custody_fixture[3]("prepared")
    output = tmp_path / "journal"
    args = _optional_cli_args(custody, custody_fixture, tmp_path)
    incumbent = m1.policy_hash(PolicySpec())
    candidate = m1.policy_hash(PolicySpec(exit_sessions=5))
    requested = []

    def respond(packet):
        turn, slot = packet["turn"], packet["probe_slot"]
        requested.append((turn, slot))
        assert packet["incumbent_policy_hash"] == incumbent
        if turn >= 2 or slot is None:
            return _optional_response(packet, "KEEP")
        assert packet["phase"] == m1.CONTINUOUS_NATIVE_OPTIONAL_PHASE
        assert "already measured in this settled window by policy hash" in packet["instruction"]
        assert "A measurement from an earlier window is not itself a duplicate here" in packet["instruction"]
        response = _optional_response(packet, "PROBE")
        if slot == 1:
            assert packet["probes"] == []
            assert set(packet["measured_policies"]) == {incumbent}
            assert candidate not in packet["allowed_parent_policy_hashes"]
        else:
            measured, = packet["probes"]
            assert measured["status"] == "measured" and measured["policy_hash"] == candidate
            assert candidate in packet["allowed_parent_policy_hashes"]
            if turn == 1:
                # Return to the incumbent with one legal edit from the measured candidate.
                response["decision"].update(parent_policy_hash=candidate, changes={"exit_sessions": 10})
            # In turn zero the same proposal repeats the current measured candidate.
        return response

    calls = _optional_transport(monkeypatch, output, respond)
    plan = _cli(monkeypatch, capsysbinary, "plan", *args, "--optional-probes")
    run = ("run", *args, "--scratch", custody_fixture[2], "--approved-plan-sha256",
           plan["plan_sha256"], "--optional-probes")
    result = _cli(monkeypatch, capsysbinary, *run)
    journal = m1.CampaignJournal(output)
    probes = [event["payload"] for event in journal.read("continuous_probe")]
    # The second window measures the identical prior-window candidate anew.
    assert [(p["status"], p["policy_hash"]) for p in probes] == [
        ("measured", candidate), ("duplicate", candidate),
        ("measured", candidate), ("duplicate", incumbent),
    ]
    assert all("metrics" not in p for p in probes if p["status"] == "duplicate")
    assert requested[:6] == [(0, 1), (0, 2), (0, None), (1, 1), (1, 2), (1, None)]
    assert [row["choice"]["action"] for row in result["commitments"]] == ["KEEP"] * 7
    for scenario, account in result["account"].items():
        assert account["fills"] == result["fixed_p0"][scenario]["fills"]
        assert account["daily_equity"] == result["fixed_p0"][scenario]["daily_equity"]
    assert len(journal.read("dispatch_intent")) == len(requested) == 11
    assert _cli(monkeypatch, capsysbinary, *run) == result
    assert calls == ["GET", "POST"] * 11


@pytest.mark.parametrize("fault", [
    "future", "stale", "unmeasured", "malformed", "flat_keep", "unknown_action", "missing_action",
    "third_probe", "ambiguous",
])
def test_optional_native_cli_blocks_without_reveal_or_redispatch(
    custody_fixture, tmp_path, monkeypatch, capsysbinary, fault,
):
    custody, _ = custody_fixture[3]("prepared")
    output = tmp_path / "journal"
    args = _optional_cli_args(custody, custody_fixture, tmp_path)
    revealed = []

    def reveal(path):
        revealed.append(path.name)
        return load_existing_data(path)

    def respond(packet):
        if fault == "third_probe":
            return _optional_response(packet, "PROBE")
        response = _optional_response(packet, "KEEP")
        if fault == "future":
            response["evidence_ids"].append("window:1:settled")
        elif fault == "stale":
            response["context_sha256"] = "0" * 64
        elif fault == "unmeasured":
            response["decision"] = {"action": "ADOPT", "policy_hash": "0" * 64}
        elif fault == "malformed":
            response["decision"]["changes"] = {"exit_sessions": 5}
        elif fault == "flat_keep" and packet["probe_slot"] is not None:
            response.update(response.pop("decision"))
        elif fault == "unknown_action" and packet["probe_slot"] is not None:
            response["decision"]["action"] = "OTHER"
        elif fault == "missing_action" and packet["probe_slot"] is not None:
            del response["decision"]["action"]
        return response

    monkeypatch.setattr(native, "load_existing_data", reveal)
    calls = _optional_transport(monkeypatch, output, respond)
    plan = _cli(monkeypatch, capsysbinary, "plan", *args, "--optional-probes")
    run = (
        "run", *args, "--scratch", custody_fixture[2], "--approved-plan-sha256",
        plan["plan_sha256"], "--optional-probes",
    )
    if fault == "ambiguous":
        append = m1.CampaignJournal.append

        def interrupted(journal, kind, payload):
            if kind == "worker_settled":
                raise KeyboardInterrupt("lost response after POST")
            return append(journal, kind, payload)

        with monkeypatch.context() as patch:
            patch.setattr(m1.CampaignJournal, "append", interrupted)
            with pytest.raises(KeyboardInterrupt, match="after POST"):
                _cli(monkeypatch, capsysbinary, *run)
        with pytest.raises(m1.UncertainDispatch, match="never redispatch"):
            _cli(monkeypatch, capsysbinary, *run)
    else:
        with pytest.raises(m1.CampaignBlocked, match="invalid continuous choice"):
            _cli(monkeypatch, capsysbinary, *run)
    restart_blocked_choice = fault in ("flat_keep", "unknown_action", "missing_action")
    if restart_blocked_choice:
        assert calls == ["GET", "POST"] and revealed == [native.QUARTERS[0][1]]
        with pytest.raises(m1.CampaignBlocked, match="invalid continuous choice"):
            _cli(monkeypatch, capsysbinary, *run)
        journal = m1.CampaignJournal(output)
        assert not journal.read("continuous_probe")
        assert len(journal.read("continuous_blocked_choice")) == 1
        assert len(journal.read("continuous_worker_receipt")) == 1
    attempted = 3 if fault == "third_probe" else 1
    assert calls == ["GET", "POST"] * attempted
    assert revealed == [native.QUARTERS[0][1]] * (2 if restart_blocked_choice or fault == "ambiguous" else 1)
    journal = m1.CampaignJournal(output)
    assert len(journal.read("dispatch_intent")) == attempted and not journal.read("continuous_committed")
    assert len(journal.read("continuous_settled")) == 1


@pytest.mark.parametrize("duplicate_member", ["decision", "action", "forced_action"])
def test_optional_native_cli_blocks_duplicate_raw_json_members(
    custody_fixture, tmp_path, monkeypatch, capsysbinary, duplicate_member,
):
    custody, _ = custody_fixture[3]("prepared")
    output = tmp_path / "journal"
    args = _optional_cli_args(custody, custody_fixture, tmp_path)
    revealed, malformed_contents = [], []
    forced = duplicate_member == "forced_action"
    attempted = 3 if forced else 1
    call_id = "window:0:choice" if forced else "window:0:decision:1"

    def reveal(path):
        revealed.append(path.name)
        return load_existing_data(path)

    def respond(packet):
        if packet["turn"] != 0:
            return _optional_response(packet, "KEEP")
        if forced and packet["probe_slot"] is not None:
            return _optional_response(packet, "PROBE")
        if not forced and packet["probe_slot"] != 1:
            return _optional_response(packet, "KEEP")
        response = _optional_response(packet, "KEEP" if forced else "PROBE")
        raw = json.dumps(response)
        if duplicate_member == "decision":
            keep = _optional_response(packet, "KEEP")["decision"]
            raw = '{"decision": ' + json.dumps(keep) + ", " + raw[1:]
        elif forced:
            assert packet["phase"] == "continuous_commit" and packet["remaining_probe_attempts"] == 0
            raw = '{"action": "ABSTAIN", ' + raw[1:]
        else:
            raw = raw.replace('"decision": {', '"decision": {"action": "KEEP", ', 1)
        assert json.loads(raw) == response  # Last-member-wins would authorize an action.
        malformed_contents.append(raw)
        return raw

    monkeypatch.setattr(native, "load_existing_data", reveal)
    calls = _optional_transport(monkeypatch, output, respond)
    plan = _cli(monkeypatch, capsysbinary, "plan", *args, "--optional-probes")
    run = (
        "run", *args, "--scratch", custody_fixture[2], "--approved-plan-sha256",
        plan["plan_sha256"], "--optional-probes",
    )
    for invocations in (1, 2):
        with pytest.raises(m1.CampaignBlocked, match=f"continuous worker failed for {call_id}; no retry"):
            _cli(monkeypatch, capsysbinary, *run)
        assert calls == ["GET", "POST"] * attempted
        assert revealed == [native.QUARTERS[0][1]] * invocations
    journal = m1.CampaignJournal(output)
    assert len(journal.read("continuous_probe")) == attempted - 1 and not journal.read("continuous_committed")
    assert len(journal.read("dispatch_intent")) == len(settled := journal.read("worker_settled")) == attempted
    assert len(journal.read("continuous_settled")) == 1
    result = settled[-1]["payload"]["result"]
    assert result["status"] == "malformed_response" and "response" not in result
    assert result["usage"] == {"input_tokens": 200, "output_tokens": 20, "cached_input_tokens": 0}
    assert malformed_contents == [result["response_text"]]


def _assert_optional_native_cli_settles_uncanonical_json(
    custody_fixture, tmp_path, monkeypatch, capsysbinary, forced, malformed_raw,
):
    custody, _ = custody_fixture[3]("prepared")
    output = tmp_path / "journal"
    args = _optional_cli_args(custody, custody_fixture, tmp_path)
    revealed, malformed_contents = [], []
    attempted = 3 if forced else 1
    call_id = "window:0:choice" if forced else "window:0:decision:1"

    def reveal(path):
        revealed.append(path.name)
        return load_existing_data(path)

    def respond(packet):
        if forced and packet["turn"] == 0 and packet["probe_slot"] is not None:
            return _optional_response(packet, "PROBE")
        response = _optional_response(packet, "KEEP")
        if packet["turn"] != 0:
            return response
        assert packet["phase"] == ("continuous_commit" if forced else m1.CONTINUOUS_NATIVE_OPTIONAL_PHASE)
        raw = malformed_raw(response)
        malformed_contents.append(raw)
        return raw

    monkeypatch.setattr(native, "load_existing_data", reveal)
    calls = _optional_transport(monkeypatch, output, respond)
    plan = _cli(monkeypatch, capsysbinary, "plan", *args, "--optional-probes")
    run = (
        "run", *args, "--scratch", custody_fixture[2], "--approved-plan-sha256",
        plan["plan_sha256"], "--optional-probes",
    )
    for invocations in (1, 2):
        with pytest.raises(m1.CampaignBlocked, match=f"continuous worker failed for {call_id}; no retry"):
            _cli(monkeypatch, capsysbinary, *run)
        assert calls == ["GET", "POST"] * attempted
        assert revealed == [native.QUARTERS[0][1]] * invocations

    journal = m1.CampaignJournal(output)
    assert len(journal.read("continuous_probe")) == attempted - 1 and not journal.read("continuous_committed")
    assert len(journal.read("dispatch_intent")) == len(settled := journal.read("worker_settled")) == attempted
    assert len(journal.read("continuous_settled")) == 1
    assert not journal.read("worker_failed")
    result = settled[-1]["payload"]["result"]
    assert settled[-1]["payload"]["call_id"] == call_id
    assert result["status"] == "malformed_response" and "response" not in result
    assert result["usage"] == {"input_tokens": 200, "output_tokens": 20, "cached_input_tokens": 0}
    assert result["provider_response_id"] == f"fixture-{attempted}" and result["provider_cost_usd"] == "0.001"
    assert malformed_contents == [result["response_text"]]


@pytest.mark.parametrize("forced", [False, True], ids=["early", "forced"])
@pytest.mark.parametrize("nonfinite", ["1e400", "-1e400", "NaN", "Infinity", "-Infinity"])
def test_optional_native_cli_settles_nonfinite_raw_json(
    custody_fixture, tmp_path, monkeypatch, capsysbinary, forced, nonfinite,
):
    def malformed_raw(response):
        raw = json.dumps(response)
        assert '"minimum_effect": 0' in raw
        return raw.replace('"minimum_effect": 0', f'"minimum_effect": {nonfinite}', 1)

    _assert_optional_native_cli_settles_uncanonical_json(
        custody_fixture, tmp_path, monkeypatch, capsysbinary, forced, malformed_raw,
    )


@pytest.mark.parametrize("forced", [False, True], ids=["early", "forced"])
def test_optional_native_cli_settles_lone_surrogate_raw_json(
    custody_fixture, tmp_path, monkeypatch, capsysbinary, forced,
):
    def malformed_raw(response):
        response["prediction"]["rationale"] = "Invalid scalar: \ud800"
        raw = json.dumps(response)
        assert "\\ud800" in raw and raw.encode("utf-8")
        return raw

    _assert_optional_native_cli_settles_uncanonical_json(
        custody_fixture, tmp_path, monkeypatch, capsysbinary, forced, malformed_raw,
    )


@pytest.mark.parametrize("phase", ["continuous_optional", m1.CONTINUOUS_NATIVE_OPTIONAL_PHASE])
def test_optional_phase_cannot_fall_through_to_legacy_transport(monkeypatch, tmp_path, phase):
    monkeypatch.setattr(httpx, "AsyncClient", lambda **_kw: pytest.fail("unexpected network client"))
    result = price_volume_model.invoke_openrouter(
        m1.BASELINE_AGENT, {"phase": phase, "experiment_contract": m1.CONTINUOUS_CONTRACT},
        runtime={"approval": native.APPROVAL, "reasoning_effort": "medium"}, worker_dir=tmp_path,
    )
    assert result["stage"] == "pre_post" and result["error_type"] == "ValueError"


_RECOVERY_FLAGS = ("--optional-probes", "--recover-commitments")


def _recovery_cli(custody_fixture, tmp_path, monkeypatch, capsysbinary, *, custody=None, name="journal"):
    if custody is None:
        custody, _ = custody_fixture[3]("prepared")
    output = tmp_path / name
    args = ("--custody", custody, "--researcher", custody_fixture[1], "--output", output)
    plan = _cli(monkeypatch, capsysbinary, "plan", *args, *_RECOVERY_FLAGS)
    run = ("run", *args, "--scratch", custody_fixture[2], "--approved-plan-sha256")
    return output, plan, args, run


@pytest.mark.parametrize("case", ["corrected", "paused", "enabled", "exhausted", "unchanged", "cap"])
def test_recovery_native_cli_preserves_choices_and_account(
    custody_fixture, price_volume_market_factory, tmp_path, monkeypatch, capsysbinary, case,
):
    _set_active_optional_fixture(custody_fixture, price_volume_market_factory, monkeypatch)
    output, plan, args, run = _recovery_cli(custody_fixture, tmp_path, monkeypatch, capsysbinary)
    v2 = _cli(monkeypatch, capsysbinary, "plan", *args, "--optional-probes")
    assert plan["mode"] == "native_optional_development_replay/v3"
    assert v2["mode"] == "native_optional_development_replay/v2"
    assert plan["plan_sha256"] != v2["plan_sha256"]
    assert plan["commitment_recovery"] == {
        "max_calls_per_decision": 3, "max_corrections_per_decision": 1,
        "invalid_commitment_fallback": "carry_forward",
    }
    assert "commitment_recovery" not in v2
    for field in ("max_dispatches", "max_provider_cost_usd", "final_call_reservation", "max_probe_attempts_per_decision"):
        assert plan[field] == v2[field]
    with pytest.raises(ValueError, match="requires the optional-probe mode"):
        _cli(monkeypatch, capsysbinary, "plan", *args, "--recover-commitments")
    for digest, flags in ((v2["plan_sha256"], _RECOVERY_FLAGS), (plan["plan_sha256"], ("--optional-probes",))):
        with pytest.raises(m1.CampaignBlocked, match="exact separately approved"):
            _cli(monkeypatch, capsysbinary, *run, digest, *flags)
    assert not output.exists()

    seen = []
    revealed = []
    originals = {}
    failure_turn = 0 if case == "enabled" else 1

    def reveal(path):
        revealed.append(path.name)
        return load_existing_data(path)

    def respond(packet):
        seen.append(packet)
        turn = packet["turn"]
        assert revealed[-1] == packet["settled_account"]["end"] == native.QUARTERS[turn][1]
        correction = packet.get("correction")
        if correction:
            old = originals[turn]
            assert correction["original_context_sha256"] == old["context_sha256"]
            assert correction["original_call_id"] == f"window:{turn}:decision:{2 if case == 'cap' else 1}"
            assert "positive threshold" in correction["validation_reason"]
            assert packet["context_sha256"] != old["context_sha256"]
            assert packet["remaining_probe_attempts"] == 0
            assert all(packet[key] == old[key] for key in (
                "evidence_ids", "incumbent_policy_hash", "incumbent_entries_enabled", "settled_account",
                "prior_decisions", "probes", "sequential_feedback", "measured_policies",
            ))
            assert m1.CampaignJournal(output).read("continuous_rejected_commitment")
        if case == "cap":
            if correction:
                return _optional_response(packet, "KEEP")
            if packet["probe_slot"] == 1:
                return _optional_response(packet, "PROBE")
            originals[turn] = packet
            raw = _optional_response(packet, "ABSTAIN")
            raw["prediction"]["minimum_effect"] = 0
            return raw
        if case == "exhausted" and turn == failure_turn and packet["probe_slot"] is not None:
            return _optional_response(packet, "PROBE")
        if case != "unchanged" and turn == failure_turn:
            if not correction:
                originals[turn] = packet
            response = _optional_response(packet, "ABSTAIN" if case == "enabled" else "KEEP")
            if case != "corrected" or not correction:
                response["prediction"]["minimum_effect"] = 0
            return response
        if case in ("paused", "enabled", "exhausted") and turn == failure_turn + 1:
            assert packet["settled_account"]["previous_boundary_disposition"] == "NO_VALID_COMMITMENT"
            assert packet["settled_account"]["previous_prediction_outcome"] is None
            assert packet["settled_account"]["matched_entry_feedback"]["factual_entries_enabled"] == (case == "enabled")
            assert packet["incumbent_entries_enabled"] == (case == "enabled")
            assert packet["sequential_feedback"] is None
            assert m1.CampaignJournal(output).read("continuous_carried_forward")
        return _optional_response(packet, "ABSTAIN" if case not in ("enabled", "unchanged") and turn == 0 else "KEEP")

    monkeypatch.setattr(native, "load_existing_data", reveal)
    calls = _optional_transport(monkeypatch, output, respond)
    result = _cli(monkeypatch, capsysbinary, *run, plan["plan_sha256"], *_RECOVERY_FLAGS)
    expected_calls = {"corrected": 8, "paused": 8, "enabled": 8, "exhausted": 9, "unchanged": 7, "cap": 21}[case]
    assert revealed == [q[1] for q in native.QUARTERS]
    assert calls == ["GET", "POST"] * expected_calls
    journal = m1.CampaignJournal(output)
    intents = [row["payload"] for row in journal.read("dispatch_intent")]
    assert len(intents) == len(journal.read("continuous_worker_receipt")) == expected_calls
    assert all(
        len(m1.canonical_json_bytes({"agent": row["agent"], "request": row["request"]})) <= m1.MAX_REQUEST_BYTES
        for row in intents
    )
    correction_calls = [row["call_id"] for row in intents if row["call_id"].endswith(":correction")]
    assert correction_calls == (
        [f"window:{turn}:correction" for turn in range(7)] if case == "cap" else
        [f"window:{failure_turn}:correction"] if case in ("corrected", "paused", "enabled") else []
    )
    missing = case in ("paused", "enabled", "exhausted")
    corrected = 7 if case == "cap" else int(case == "corrected")
    assert result["decision_coverage"] == {
        "first_pass": 7 - int(missing) - corrected, "corrected": corrected,
        "no_valid_commitment": int(missing),
    }
    assert len(result["settlements"]) == 8 and len(result["commitments"]) == 7 - int(missing)
    assert result["metering"]["settled_dispatches"] == expected_calls
    assert len(journal.read("continuous_rejected_commitment")) == (
        7 if case == "cap" else 2 if case in ("paused", "enabled") else int(case != "unchanged")
    )
    assert len(result["carry_forwards"]) == int(missing)
    if missing:
        carry = result["carry_forwards"][0]
        assert carry["entries_enabled"] == (case == "enabled")
        assert carry["window"] == failure_turn
        assert carry["reason"] == ("no_correction_slot" if case == "exhausted" else "correction_rejected")
        assert set(carry).isdisjoint({"choice", "prediction"})
        assert carry["after_settlement_sha256"] == m1.content_hash(result["settlements"][failure_turn])
        assert all(row["as_of"] != carry["as_of"] for row in result["commitments"])
    if case in ("enabled", "unchanged"):
        for scenario in ("base", "stress"):
            assert result["account"][scenario]["fills"] == result["fixed_p0"][scenario]["fills"]
            assert result["account"][scenario]["daily_equity"] == result["fixed_p0"][scenario]["daily_equity"]
            assert result["account"][scenario]["continuity"] == result["fixed_p0"][scenario]["continuity"]
        assert result["account"]["base"]["fills"]  # Includes real synthetic next-open activity, not a vacuous check.
    if case == "corrected":
        assert result["commitments"][1]["choice"]["action"] == "KEEP"
        assert result["commitments"][1]["disposition"] == "corrected"
        assert result["settlements"][2]["previous_prediction_outcome"] is not None
    with pytest.raises(m1.CampaignBlocked, match="claim does not match"):
        _cli(monkeypatch, capsysbinary, *run, v2["plan_sha256"], "--optional-probes")
    assert _cli(monkeypatch, capsysbinary, *run, plan["plan_sha256"], *_RECOVERY_FLAGS) == result
    assert calls == ["GET", "POST"] * expected_calls


@pytest.mark.parametrize("fault", ["reject", "commit", "carry", "unknown_settlement", "wrong_context", "unknown_action"])
def test_recovery_native_cli_restart_and_hard_stops(custody_fixture, tmp_path, monkeypatch, capsysbinary, fault):
    output, plan, _, run = _recovery_cli(custody_fixture, tmp_path, monkeypatch, capsysbinary)
    run = (*run, plan["plan_sha256"], *_RECOVERY_FLAGS)
    append = m1.CampaignJournal.append
    revealed = []

    def reveal(path):
        revealed.append(path.name)
        return load_existing_data(path)

    def respond(packet):
        if packet["turn"] != 0:
            return _optional_response(packet, "KEEP")
        action = "KEEP" if packet.get("correction") and fault != "carry" else "ABSTAIN"
        raw = _optional_response(packet, action)
        raw["prediction"]["minimum_effect"] = 0
        if fault == "wrong_context":
            raw["context_sha256"] = "0" * 64
        if fault == "unknown_action":
            raw["decision"]["action"] = "OTHER"
        return raw

    def interrupt(journal, kind, payload):
        interrupted = {
            "reject": "continuous_rejected_commitment", "commit": "continuous_committed",
            "carry": "continuous_carried_forward", "unknown_settlement": "worker_settled",
        }[fault]
        if kind == interrupted and (fault != "unknown_settlement" or payload["call_id"] == "window:0:correction"):
            raise KeyboardInterrupt(f"lost process at {kind}")
        return append(journal, kind, payload)

    monkeypatch.setattr(native, "load_existing_data", reveal)
    calls = _optional_transport(monkeypatch, output, respond)
    if fault in ("wrong_context", "unknown_action"):
        for _ in range(2):
            with pytest.raises(m1.CampaignBlocked, match="further revelation is blocked"):
                _cli(monkeypatch, capsysbinary, *run)
        assert calls == ["GET", "POST"]
        assert revealed == [native.QUARTERS[0][1]] * 2
        journal = m1.CampaignJournal(output)
        assert not journal.read("continuous_rejected_commitment")
        assert not journal.read("continuous_carried_forward")
        return
    with monkeypatch.context() as patch:
        patch.setattr(m1.CampaignJournal, "append", interrupt)
        with pytest.raises(KeyboardInterrupt, match="lost process"):
            _cli(monkeypatch, capsysbinary, *run)
    assert calls == ["GET", "POST"] * (1 if fault == "reject" else 2)
    assert revealed == [native.QUARTERS[0][1]]
    if fault == "unknown_settlement":
        with pytest.raises(m1.UncertainDispatch, match="never redispatch"):
            _cli(monkeypatch, capsysbinary, *run)
        assert calls == ["GET", "POST"] * 2
        assert revealed == [native.QUARTERS[0][1]] * 2
        journal = m1.CampaignJournal(output)
        assert not journal.read("continuous_carried_forward")
        assert not journal.read("continuous_committed")
        return
    result = _cli(monkeypatch, capsysbinary, *run)
    assert result["status"] == "complete" and calls == ["GET", "POST"] * 8
    assert result["decision_coverage"]["no_valid_commitment"] == int(fault == "carry")
    journal = m1.CampaignJournal(output)
    assert [
        row["payload"]["call_id"] for row in journal.read("dispatch_intent")
    ].count("window:0:correction") == 1
    assert _cli(monkeypatch, capsysbinary, *run) == result
    assert calls == ["GET", "POST"] * 8


def test_recovery_native_cli_correction_context_is_future_invariant(
    custody_fixture, tmp_path, monkeypatch, capsysbinary,
):
    corpus, artifact, _, prepare = custody_fixture
    researcher = ResearcherArtifact.from_agent({**m1.BASELINE_AGENT, "research_notes": "x" * 5500})
    artifact.write_bytes(researcher.contents)
    monkeypatch.setattr(native, "RESEARCHER", researcher.sha256)
    packets = []
    results = []

    def respond(packet):
        packets[-1].append(packet)
        turn, slot = packet["turn"], packet["probe_slot"]
        action = "KEEP"
        if turn == 2:
            if slot == 1:
                action = "PROBE"
            elif slot == 2:
                action = "ABSTAIN"
        raw = _optional_response(packet, action)
        raw["prediction"]["rationale"] += " 例" * 1000
        if turn == 2 and slot == 2:
            raw["prediction"]["minimum_effect"] = 0
        return raw

    for arm in ("before", "after"):
        if arm == "after":
            database = corpus / "pit_bundle.sqlite3"
            with sqlite3.connect(database) as connection:
                connection.execute("UPDATE price SET volume=volume+123 WHERE ticker='AAA' AND trade_date=?",
                                   (native.QUARTERS[-1][1],))
            manifest = corpus / "bundle_manifest.json"
            manifest.write_bytes(m1.canonical_json_bytes({
                **json.loads(manifest.read_text()), "bundle_sha256": m1.file_hash(database),
            }))
            monkeypatch.setattr(native, "CORPUS", native._hash_inputs(corpus))
        custody, _ = prepare(arm, f"{arm}-journal")
        output, plan, _, run = _recovery_cli(
            custody_fixture, tmp_path, monkeypatch, capsysbinary, custody=custody, name=f"{arm}-journal",
        )
        packets.append([])
        calls = _optional_transport(monkeypatch, output, respond)
        results.append(_cli(monkeypatch, capsysbinary, *run, plan["plan_sha256"], *_RECOVERY_FLAGS))
        assert calls == ["GET", "POST"] * 9
        assert results[-1]["decision_coverage"] == {"first_pass": 6, "corrected": 1, "no_valid_commitment": 0}
        assert all(
            len(m1.canonical_json_bytes({"agent": row["payload"]["agent"], "request": row["payload"]["request"]}))
            <= m1.MAX_REQUEST_BYTES
            for row in m1.CampaignJournal(output).read("dispatch_intent")
        )
    assert packets[0] == packets[1]
    assert results[0]["settlements"][-1]["input_prefix_sha256"] != results[1]["settlements"][-1]["input_prefix_sha256"]
    correction, = [packet for packet in packets[0] if packet.get("correction")]
    original, = [packet for packet in packets[0] if packet["context_sha256"] == correction["correction"]["original_context_sha256"]]
    assert correction["evidence_ids"] == original["evidence_ids"]
    assert correction["settled_account"] == original["settled_account"]
    assert correction["prior_decisions"] == original["prior_decisions"]
    assert correction["probes"] == original["probes"]
    assert original.get("omitted_older_decisions") or any(
        row.get("rationale_truncated") for row in (*original["prior_decisions"], *original["probes"])
    )


@pytest.mark.parametrize(("fault", "dispatches"), [
    ("forced_missing_action", 3), ("correction_unknown_action", 2), ("stale_probe", 1),
])
def test_recovery_native_cli_blocks_unrecognized_commitments_and_stale_probes(
    custody_fixture, tmp_path, monkeypatch, capsysbinary, fault, dispatches,
):
    output, plan, _, run = _recovery_cli(custody_fixture, tmp_path, monkeypatch, capsysbinary)
    run = (*run, plan["plan_sha256"], *_RECOVERY_FLAGS)
    revealed = []

    def reveal(path):
        revealed.append(path.name)
        return load_existing_data(path)

    def respond(packet):
        if packet["turn"] != 0:
            return _optional_response(packet, "KEEP")
        if fault == "forced_missing_action":
            if packet["probe_slot"] is not None:
                return _optional_response(packet, "PROBE")
            raw = _optional_response(packet, "KEEP")
            del raw["action"]
        elif fault == "correction_unknown_action":
            if packet.get("correction"):
                return {**_optional_response(packet, "KEEP"), "action": "OTHER"}
            raw = _optional_response(packet, "ABSTAIN")
            raw["prediction"]["minimum_effect"] = 0
        elif packet["probe_slot"] == 1:
            raw = _optional_response(packet, "PROBE")
            raw["context_sha256"] = "0" * 64
        else:
            raw = _optional_response(packet, "KEEP")
        return raw

    monkeypatch.setattr(native, "load_existing_data", reveal)
    calls = _optional_transport(monkeypatch, output, respond)
    for attempts in (1, 2):
        with pytest.raises(m1.CampaignBlocked, match="further revelation is blocked"):
            _cli(monkeypatch, capsysbinary, *run)
        assert calls == ["GET", "POST"] * dispatches
        assert revealed == [native.QUARTERS[0][1]] * attempts
    journal = m1.CampaignJournal(output)
    assert len(journal.read("continuous_worker_receipt")) == dispatches
    assert len(journal.read("continuous_blocked_choice")) == 1
    assert not journal.read("continuous_carried_forward")
    assert not journal.read("continuous_committed")
