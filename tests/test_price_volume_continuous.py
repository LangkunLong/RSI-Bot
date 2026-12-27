from __future__ import annotations

import pytest

from core.price_volume_research import (
    BASE_COST_SCENARIO,
    STRESS_COST_SCENARIO,
    PolicyActivation,
    PolicySpec,
    evaluate_policy,
    evaluate_policy_schedule,
)


from scripts.research_replay import _frozen


def _prefix(data, end):
    return {
        **data,
        "bars": data["bars"].loc[data["bars"]["date"] <= end].copy(),
        "membership": data["membership"].loc[data["membership"]["effective_date"] <= end].copy(),
        "sessions": tuple(day for day in data["sessions"] if day <= end),
        "metadata": {**data["metadata"], "data_cutoff": end},
    }


@pytest.fixture
def crossing_market(price_volume_market_factory):
    return price_volume_market_factory(
        sessions=232,
        close_overrides={("AAA", 192): 15, ("AAA", 199): 22, ("BBB", 200): 43, ("AAA", 201): 18},
        volume_overrides={("AAA", 199): 1800, ("BBB", 200): 1800},
    )


@pytest.mark.parametrize("scenario", [BASE_COST_SCENARIO, STRESS_COST_SCENARIO])
def test_schedule_retains_legacy_parity_and_commits_pending_intents(crossing_market, scenario):
    data = crossing_market
    sessions = data["sessions"]
    start, cut, end = sessions[200], sessions[200], sessions[211]
    p0 = PolicySpec()
    schedule = (PolicyActivation(start, p0),)
    intermediate = evaluate_policy_schedule(
        _prefix(data, cut), schedule, start=start, end=cut, boundary=True, friction_scenario=scenario,
    )
    legacy = evaluate_policy(data, p0, start=start, end=end, friction_scenario=scenario)
    continuous = evaluate_policy_schedule(
        _prefix(data, end), schedule, start=start, end=end, boundary=False, friction_scenario=scenario,
    )
    assert continuous.pop("continuity")["cash_cents"] == round(legacy["last_valuation"]["cash"] * 100)
    assert continuous == legacy
    assert [fill["ticker"] for fill in intermediate["fills"]] == ["AAA"]
    assert intermediate["open_positions"][0]["ticker"] == "AAA"
    assert intermediate["pending_intents"]["entries"][0]["intent_id"] == f"{cut}:BUY:BBB"
    assert intermediate["fills"] == continuous["fills"][:1]
    assert intermediate["daily_equity"] == continuous["daily_equity"][:1]


@pytest.mark.parametrize("stress", [False, True])
def test_same_policy_matches_the_untouched_v1_evaluator(crossing_market, stress):
    # A second wrapper over the current loop cannot detect shared drift.
    # Reconstruct this same market and receipt in the archived v1 process.
    program = """
from core.price_volume_agents import canonical_json_bytes
from core.price_volume_research import BASE_COST_SCENARIO, STRESS_COST_SCENARIO, PolicySpec, evaluate_policy
from tests.conftest import price_volume_market_factory

data = price_volume_market_factory.__wrapped__()(
    sessions=232,
    close_overrides={("AAA", 192): 15, ("AAA", 199): 22, ("BBB", 200): 43, ("AAA", 201): 18},
    volume_overrides={("AAA", 199): 1800, ("BBB", 200): 1800},
)
answer = evaluate_policy(
    data, PolicySpec(), start=data["sessions"][200], end=data["sessions"][211],
    friction_scenario=STRESS_COST_SCENARIO if sys.argv[1] == "stress" else BASE_COST_SCENARIO,
)
sys.stdout.buffer.write(canonical_json_bytes(answer))
"""
    archived = _frozen._run(program, "stress" if stress else "base")
    data = crossing_market
    start, end = data["sessions"][200], data["sessions"][211]
    scenario = STRESS_COST_SCENARIO if stress else BASE_COST_SCENARIO
    p0 = PolicySpec()
    fixed = evaluate_policy(data, p0, start=start, end=end, friction_scenario=scenario)
    carried = evaluate_policy_schedule(
        _prefix(data, end), (PolicyActivation(start, p0),),
        start=start, end=end, boundary=False, friction_scenario=scenario,
    )
    assert archived["fills"] and archived["daily_equity"]
    assert carried.pop("continuity")["cash_cents"] == round(archived["last_valuation"]["cash"] * 100)
    assert carried == fixed == archived


def test_switch_changes_only_next_close_actions_and_preserves_prior_pending_buy(crossing_market):
    data = crossing_market
    days = data["sessions"]
    start, cut, after, end = (days[i] for i in (200, 200, 201, 204))
    p0, chosen = PolicySpec(), PolicySpec(exit_sessions=5)
    initial = (PolicyActivation(start, p0),)
    signal = evaluate_policy_schedule(_prefix(data, cut), initial, start=start, end=cut, boundary=True)
    assert signal["pending_intents"]["entries"][0]["policy"] == p0.settings()

    continued = evaluate_policy_schedule(
        _prefix(data, after), (*initial, PolicyActivation(after, chosen)),
        start=start, end=after, boundary=True,
    )
    assert continued["fills"][1]["date"] == after
    assert continued["fills"][1]["ticker"] == "BBB"
    buy_intent = continued["continuity"]["fill_intents"][1]
    assert buy_intent["intent_id"] == signal["pending_intents"]["entries"][0]["intent_id"]
    assert buy_intent["policy"] == p0.settings()
    assert continued["pending_intents"]["exits"] == [{
        "intent_id": f"{after}:SELL:AAA", "ticker": "AAA", "side": "SELL", "signal_date": after,
        "policy": chosen.settings(), "reason": "prior_low_break",
    }]
    assert continued["open_positions"][0]["entry_cash_cost"] == signal["open_positions"][0]["entry_cash_cost"]

    final = evaluate_policy_schedule(
        _prefix(data, end), (*initial, PolicyActivation(after, chosen)),
        start=start, end=end, boundary=False,
    )
    sell = [row for row in final["fills"] if row["ticker"] == "AAA" and row["side"] == "SELL"]
    assert [row["date"] for row in sell] == [days[202]]
    assert final["continuity"]["fill_intents"][2]["policy"] == chosen.settings()
    assert final["continuity"]["cash_cents"] == 10_000_000 + sum(round(row["cash_delta"] * 100) for row in final["fills"])
    kept = evaluate_policy_schedule(_prefix(data, end), initial, start=start, end=end, boundary=False)
    assert not [row for row in kept["fills"] if row["ticker"] == "AAA" and row["side"] == "SELL"]


def test_first_close_abstention_preserves_warmup_order_at_open(crossing_market):
    start = crossing_market["sessions"][200]
    p0 = PolicySpec()
    data = _prefix(crossing_market, start)
    args = {"start": start, "end": start, "boundary": True, "opening_policy": p0}
    keep = evaluate_policy_schedule(data, (PolicyActivation(start, p0),), **args)
    abstain = evaluate_policy_schedule(data, (PolicyActivation(start, p0, allow_entries=False),), **args)
    assert [fill["ticker"] for fill in keep["fills"]] == ["AAA"]
    assert [order["ticker"] for order in keep["pending_intents"]["entries"]] == ["BBB"]
    assert abstain["fills"] == keep["fills"]
    assert abstain["continuity"]["fill_intents"] == keep["continuity"]["fill_intents"]
    assert abstain["pending_intents"]["entries"] == []


@pytest.fixture
def replay_fixture(price_volume_market_factory):
    from core import price_volume_agents as m1
    from core.price_volume_episodes import ResearcherArtifact
    from core.price_volume_research import research_prefix_digest
    from core.selection.continuous import Window, plan_replay

    data = price_volume_market_factory(
        sessions=251, tickers=("AAA", "BBB", "CCC"),
        close_overrides={("AAA", 192): 15, ("AAA", 199): 22, ("BBB", 200): 43, ("AAA", 201): 18,
                         ("CCC", 205): 43, ("AAA", 206): 16.5},
        volume_overrides={("AAA", 199): 1800, ("BBB", 200): 1800, ("CCC", 205): 1800},
    )
    sessions = data["sessions"]
    chunks = (sessions[200:206], *(sessions[i:i + 5] for i in range(206, 246, 5)))
    windows = tuple(Window(part, research_prefix_digest(_prefix(data, part[-1]), part[-1])) for part in chunks)
    warmup = sessions[:200]
    researcher = ResearcherArtifact.from_agent(m1.BASELINE_AGENT)
    plan = plan_replay(warmup, windows, researcher)
    return data, warmup, windows, researcher, plan


def _scripted(request):
    from core import price_volume_agents as m1

    turn = request["turn"]
    first_evidence, *_ = request["evidence_ids"]
    response = {
        "context_sha256": request["context_sha256"],
        "evidence_ids": [first_evidence],
        "prediction": {
            "rationale": "Check whether the shorter exit reduces peak to trough loss.",
            "metric": "max_drawdown", "direction": "decrease", "minimum_effect": 0.001, "prior_verdict": None,
        },
    }
    feedback = request.get("sequential_feedback")
    if feedback:
        response["prediction"]["prior_verdict"] = feedback["hypothesis_outcome"]["verdict"]
        if feedback["evidence_id"] not in response["evidence_ids"]:
            response["evidence_ids"].append(feedback["evidence_id"])
    if request["phase"] == "continuous_probe":
        incumbent = request["incumbent_policy_hash"]
        if turn > 0:
            return {"status": "complete", "usage": {"input_tokens": 1, "output_tokens": 1},
                    "provider_cost_usd": "0", "response": {}}
        response.update(parent_policy_hash=incumbent, changes={"exit_sessions": 5})
    else:
        action = "ABSTAIN" if turn == 1 else "KEEP"
        policy_hash = None if action == "ABSTAIN" else request["incumbent_policy_hash"]
        if turn == 0:
            first = request["probes"][0]
            assert first["eligible"], first
            assert request["probes"][1]["status"] == "duplicate"
            action, policy_hash = "ADOPT", first["policy_hash"]
            if first["evidence_id"] not in response["evidence_ids"]:
                response["evidence_ids"].append(first["evidence_id"])
        response.update(action=action, policy_hash=policy_hash)
        assert m1._worker_schema_for_request(request) == m1.CONTINUOUS_DECISION_SCHEMA
    return {
        "status": "complete", "usage": {"input_tokens": 1, "output_tokens": 1},
        "provider_cost_usd": "0", "response": response,
    }


def _runner(tmp_path, fixture, *, name="result"):
    from core.selection.continuous import run_replay

    data, warmup, windows, researcher, plan = fixture
    output = tmp_path / name
    scratch = tmp_path / "scratch"
    scratch.mkdir(exist_ok=True)

    def run(*, worker=None, reveal=None, digest=None):
        return run_replay(
            output, warmup=warmup, windows=windows, researcher=researcher,
            approved_plan_sha256=digest or plan["plan_sha256"],
            reveal=reveal or (lambda end: _prefix(data, end)), scratch=scratch,
            fixture_worker=worker or (lambda agent, request, **_: _scripted(request)),
        )

    return output, run


def test_eight_decisions_continuous_and_replayed(tmp_path, replay_fixture):
    from core import price_volume_agents as m1

    data, _, windows, _, _ = replay_fixture
    output, run = _runner(tmp_path, replay_fixture)
    requested = []

    def reveal(end):
        if requested:
            assert len(m1.CampaignJournal(output).read("continuous_committed")) == len(requested)
        requested.append(end)
        return _prefix(data, end)

    def worker(agent, request, **kwargs):
        assert request["settled_account"]["end"] == requested[-1]
        assert "matched_entry_feedback" not in request["settled_account"]
        # The next date and prefix pin cannot enter a worker packet.
        if len(requested) < len(windows):
            assert windows[len(requested)].sessions[0] not in str(request)
            assert windows[len(requested)].prefix_sha256 not in str(request)
        return _scripted(request)

    result = run(reveal=reveal, worker=worker)
    assert requested == [window.sessions[-1] for window in windows]
    assert len(result["settlements"]) == 9
    assert all("matched_entry_feedback" not in row for row in result["settlements"])
    assert [row["choice"]["action"] for row in result["commitments"]] == ["ADOPT", "ABSTAIN", *["KEEP"] * 6]
    assert len(m1.CampaignJournal(output).read("dispatch_intent")) == 24
    assert len(m1.CampaignJournal(output).read("continuous_worker_receipt")) == 24
    journal = m1.CampaignJournal(output)
    assert journal.read("continuous_probe")[1]["payload"]["status"] == "duplicate"
    assert journal.read("continuous_probe")[2]["payload"]["status"] == "invalid"
    for scenario, account in result["account"].items():
        assert len(account["daily_equity"]) == sum(len(window.sessions) for window in windows)
        previous_close_buy = [order for order in account["continuity"]["fill_intents"] if order["ticker"] == "CCC"]
        assert previous_close_buy[0]["signal_date"] == windows[0].sessions[-1]
        assert previous_close_buy[0]["policy"] == PolicySpec().settings()
        assert account["continuity"]["cash_cents"] == 10_000_000 + sum(
            round(row["cash_delta"] * 100) for row in account["fills"]
        ), scenario
        assert account["last_valuation"]["equity"] == pytest.approx(
            account["last_valuation"]["cash"] + sum(p["market_value"] for p in account["open_positions"])
        )
    assert run(worker=lambda *a, **k: pytest.fail("unexpected replay dispatch")) == result
    assert len(journal.read("dispatch_intent")) == 24


@pytest.mark.parametrize("kind", ["continuous_settled", "continuous_committed"])
@pytest.mark.parametrize("before", [True, False])
def test_restart_at_settlement_or_commit(tmp_path, monkeypatch, replay_fixture, kind, before):
    from core import price_volume_agents as m1

    fixture = _two_windows(replay_fixture)
    output, run = _runner(tmp_path, fixture)
    original = m1.CampaignJournal.append
    stopped = False

    def crash(self, event_type, payload):
        nonlocal stopped
        interrupt = event_type == kind and not stopped
        if interrupt and before:
            stopped = True
            raise InterruptedError("before durable write")
        result = original(self, event_type, payload)
        if interrupt:
            stopped = True
            raise InterruptedError("after durable write")
        return result

    with monkeypatch.context() as patch:
        patch.setattr(m1.CampaignJournal, "append", crash)
        with pytest.raises(InterruptedError):
            run()
    got = run()
    baseline, uninterrupted = _runner(tmp_path, fixture, name="uninterrupted")
    assert got == uninterrupted()
    assert m1.CampaignJournal(output).read() == m1.CampaignJournal(baseline).read()


def test_ambiguous_dispatch_never_retries(tmp_path, replay_fixture):
    from core import price_volume_agents as m1

    output, run = _runner(tmp_path, replay_fixture)

    def crash(*args, **kwargs):
        raise KeyboardInterrupt("post-intent")

    with pytest.raises(KeyboardInterrupt):
        run(worker=crash)
    with pytest.raises(m1.UncertainDispatch, match="never redispatch"):
        run(worker=lambda *a, **k: pytest.fail("ambiguous dispatch retried"))
    assert len(m1.CampaignJournal(output).read("dispatch_intent")) == 1


@pytest.mark.parametrize("corrupt", ["future_citation", "wrong_verdict", "missing_feedback_citation"])
def test_blocks_forged_future_choice_and_does_not_reveal_next(tmp_path, replay_fixture, corrupt):
    from core import price_volume_agents as m1

    data, _, windows, _, _ = replay_fixture
    _, run = _runner(tmp_path, replay_fixture)

    def worker(agent, request, **kwargs):
        result = _scripted(request)
        if request["phase"] == "continuous_commit":
            feedback = request["sequential_feedback"]
            assert feedback is not None
            if corrupt == "future_citation":
                result["response"]["evidence_ids"].append("window:8:settled")
            elif corrupt == "wrong_verdict":
                result["response"]["prediction"]["prior_verdict"] = None
            else:
                result["response"]["evidence_ids"].remove(feedback["evidence_id"])
        return result

    def reveal(end):
        assert end == windows[0].sessions[-1]
        return _prefix(data, end)

    with pytest.raises(m1.CampaignBlocked, match="invalid continuous choice"):
        run(worker=worker, reveal=reveal)


def test_future_change_cannot_alter_committed_prefix(tmp_path, replay_fixture):
    from core import price_volume_agents as m1

    data, _, windows, _, _ = replay_fixture
    output, run = _runner(tmp_path, replay_fixture)
    requests = []

    def reveal(end):
        prefix = _prefix(data, end)
        if end != windows[0].sessions[-1]:
            prefix["bars"].loc[prefix["bars"]["date"] == end, "volume"] = 5.0
        return prefix

    def worker(agent, request, **kwargs):
        requests.append(request["context_sha256"])
        return _scripted(request)

    with pytest.raises(m1.CampaignBlocked, match="frozen prefix"):
        run(worker=worker, reveal=reveal)
    assert len(requests) == 3
    commits = m1.CampaignJournal(output).read("continuous_committed")
    assert len(commits) == 1
    result = run(worker=worker)
    assert commits[0]["payload"] == result["commitments"][0]
    assert len(requests) == 24


def test_blocks_extra_or_forged_settlement(tmp_path, replay_fixture):
    from core import price_volume_agents as m1

    output, run = _runner(tmp_path, replay_fixture)
    run()
    journal = m1.CampaignJournal(output)
    journal.append("continuous_settled", {"window": 9, "account_sha256": "0" * 64})
    with pytest.raises(m1.CampaignBlocked, match="extra event"):
        run(worker=lambda *a, **k: pytest.fail("unexpected dispatch"))


def _two_windows(fixture):
    from core.selection.continuous import plan_replay

    data, warmup, windows, researcher, _ = fixture
    return data, warmup, windows[:2], researcher, plan_replay(warmup, windows[:2], researcher)


@pytest.mark.parametrize("change", ["missing", "forged"])
def test_rejects_missing_or_forged_settled_evidence(tmp_path, replay_fixture, change):
    from core import price_volume_agents as m1

    fixture = _two_windows(replay_fixture)
    source, generate = _runner(tmp_path, fixture)
    output, replay = _runner(tmp_path, fixture, name="corrupt")
    generate()
    records = m1.CampaignJournal(source).read()
    corrupted = m1.CampaignJournal(output, create_identity=records[0]["payload"]["identity"])
    for row in records[1:]:
        if row["event_type"] == "continuous_settled":
            if change == "missing":
                continue
            row["payload"]["account_sha256"] = "1" * 64
        corrupted.append(row["event_type"], row["payload"])
    with pytest.raises(m1.CampaignBlocked, match="continuous_settled"):
        replay(worker=lambda *a, **k: pytest.fail("unverified journal dispatched"))


def test_valid_future_perturbation_only_changes_later_result(tmp_path, replay_fixture):
    from dataclasses import replace

    from core.price_volume_research import research_prefix_digest
    from core.selection.continuous import plan_replay

    data, warmup, windows, researcher, plan = _two_windows(replay_fixture)
    changed = _prefix(data, windows[-1].sessions[-1])
    rows = changed["bars"]["date"] == windows[-1].sessions[-1]
    changed["bars"].loc[rows, "volume"] *= 2
    windows_changed = (*windows[:-1], replace(
        windows[-1], prefix_sha256=research_prefix_digest(changed, windows[-1].sessions[-1]),
    ))
    _, left = _runner(tmp_path, (data, warmup, windows, researcher, plan))
    _, right = _runner(
        tmp_path, (changed, warmup, windows_changed, researcher, plan_replay(warmup, windows_changed, researcher)),
        name="changed-future",
    )
    old, new = left(), right()
    assert old["plan_sha256"] != new["plan_sha256"]
    assert old["commitments"] == new["commitments"]
    assert old["settlements"][0] == new["settlements"][0]
    assert old["settlements"][-1]["input_prefix_sha256"] != new["settlements"][-1]["input_prefix_sha256"]


def test_refuses_wrong_plan_or_exposed_future_rows(tmp_path, replay_fixture):
    from core import price_volume_agents as m1

    data, _, windows, _, _ = replay_fixture
    _, run = _runner(tmp_path, _two_windows(replay_fixture))
    with pytest.raises(m1.CampaignBlocked, match="approved digest"):
        run(digest="0" * 64, reveal=lambda cutoff: pytest.fail("reveal before plan verified"))

    def future(cutoff):
        return {**_prefix(data, cutoff), "bars": data["bars"]}

    with pytest.raises(m1.CampaignBlocked, match="future or unregistered rows"):
        run(reveal=future, worker=lambda *a, **k: pytest.fail("worker saw future rows"))
    assert windows[0].sessions[-1] < data["sessions"][-1]


def test_window_diagnostics_project_only_quarter_receipts(crossing_market):
    from core.selection.continuous import Window, _evaluate, _window_metrics

    sessions = crossing_market["sessions"]
    start, first, end = sessions[200], sessions[201], sessions[205]
    window = Window(sessions[201:206], "a" * 64)
    results = _evaluate(
        _prefix(crossing_market, end), (PolicyActivation(start, PolicySpec()),), start, end, True,
    )
    for scenario, reduced in _window_metrics(results, window).items():
        row = results[scenario]
        diag = reduced["diagnostics"]
        marks = [mark for mark in row["daily_equity"] if first <= mark["date"] <= end]
        fills = [fill for fill in row["fills"] if first <= fill["date"] <= end]
        assert len(fills) < len(row["fills"])  # prior quarter BUY must not be charged again
        assert diag["buy_fills"] == sum(fill["side"] == "BUY" for fill in fills)
        assert diag["sell_fills"] == sum(fill["side"] == "SELL" for fill in fills)
        assert diag["mean_close_exposure"] == pytest.approx(sum(mark["exposure"] for mark in marks) / len(marks))
        assert diag["end_cash_usd"] == row["continuity"]["cash_cents"] / 100
        assert diag["end_open_positions"] == len(row["open_positions"])
        assert diag["turnover_over_window_open_equity"] == pytest.approx(
            sum(fill["gross_value"] for fill in fills) / reduced["metrics"]["initial_equity"]
        )
        assert diag["friction_usd"] == pytest.approx(sum(
            fill[k] for fill in fills for k in ("spread_cost_usd", "market_impact_cost_usd", "commission_usd")
        ))
        assert sum(diag["prior_close_spy_regime_sessions"].values()) == len(window.sessions)
        assert diag["last_evaluated_signal_close_spy_regime"] == row["continuity"]["prior_close_spy_regime"]
        assert "signal_funnel" not in diag  # no synthetic counts for unrecorded opportunities


def test_probe_after_abstention_compares_equal_entry_permission(tmp_path, price_volume_market_factory):
    from core import price_volume_agents as m1
    from core.price_volume_episodes import ResearcherArtifact
    from core.price_volume_research import research_prefix_digest
    from core.selection.continuous import Window, plan_replay

    # Entering the stock during the abstaining window would raise portfolio value.
    # The shorter exit is inert over this history, so it must not get that credit.
    data = price_volume_market_factory(
        sessions=215, tickers=("AAA",),
        close_overrides={("AAA", 206): 22, ("AAA", 207): 23, ("AAA", 208): 24, ("AAA", 209): 25},
        volume_overrides={("AAA", 206): 1800},
    )
    sessions = data["sessions"]
    windows = tuple(
        Window(part, research_prefix_digest(_prefix(data, part[-1]), part[-1]))
        for part in (sessions[200:205], sessions[205:210], sessions[210:215])
    )
    warmup = sessions[:200]
    researcher = ResearcherArtifact.from_agent(m1.BASELINE_AGENT)
    plan = plan_replay(warmup, windows, researcher)
    output, run = _runner(tmp_path, (data, warmup, windows, researcher, plan))

    def worker(_agent, request, **_kwargs):
        result = _scripted({**request, "turn": 2})
        if request["turn"] == 0 and request["phase"] == "continuous_commit":
            result["response"].update(action="ABSTAIN", policy_hash=None)
        if request["turn"] == 1 and request["phase"] == "continuous_probe" and request["probe_slot"] == 1:
            result["response"] = {
                "context_sha256": request["context_sha256"],
                "evidence_ids": request["evidence_ids"][:1],
                "parent_policy_hash": request["incumbent_policy_hash"],
                "changes": {"exit_sessions": 5},
                "prediction": {
                    "rationale": "A shorter exit should improve annualized return.",
                    "metric": "cagr", "direction": "increase", "minimum_effect": 0.001, "prior_verdict": None,
                },
            }
            feedback = request["sequential_feedback"]
            result["response"]["prediction"]["prior_verdict"] = feedback["hypothesis_outcome"]["verdict"]
            if feedback["evidence_id"] not in result["response"]["evidence_ids"]:
                result["response"]["evidence_ids"].append(feedback["evidence_id"])
        return result

    result = run(worker=worker)
    assert result["commitments"][0]["choice"]["action"] == "ABSTAIN"
    measured = m1.CampaignJournal(output).find("continuous_probe", "evidence_id", "window:1:probe:1")[0]["payload"]
    assert measured["status"] == "measured"
    for scenario, candidate in measured["metrics"].items():
        assert result["settlements"][1]["portfolio"][scenario]["metrics"]["total_return"] == 0
        assert candidate["metrics"]["total_return"] > 0
    assert measured["hypothesis_outcome"] == {"verdict": "rejected", "signed_effects": {"base": 0.0, "stress": 0.0}}


def test_failed_result_is_not_a_reusable_worker_settlement(tmp_path, replay_fixture):
    from core import price_volume_agents as m1

    fixture = _two_windows(replay_fixture)
    source, run = _runner(tmp_path, fixture)
    original = run()
    assert run(worker=lambda *_a, **_k: pytest.fail("settled worker redispatched")) == original

    target, restore = _runner(tmp_path, fixture, name="failed")
    records = m1.CampaignJournal(source).read()
    journal = m1.CampaignJournal(target, create_identity=records[0]["payload"]["identity"])
    changed = False
    for row in records[1:]:
        event = row["event_type"]
        if event == "worker_settled" and not changed:
            event = "worker_failed"
            changed = True
        journal.append(event, row["payload"])
    assert changed
    with pytest.raises(m1.CampaignBlocked, match="worker failed"):
        restore(worker=lambda *_a, **_k: pytest.fail("failed worker redispatched"))


def test_worker_request_mutation_cannot_authorize_false_citation(tmp_path, replay_fixture):
    from core import price_volume_agents as m1

    fixture = _two_windows(replay_fixture)
    _, run = _runner(tmp_path, fixture)
    exposed = []

    def worker(_agent, request, **_kwargs):
        result = _scripted(request)
        if request["phase"] == "continuous_commit":
            false_id = "window:8:settled"
            request["evidence_ids"].append(false_id)
            result["response"]["evidence_ids"].append(false_id)
        return result

    def reveal(end):
        exposed.append(end)
        return _prefix(fixture[0], end)

    with pytest.raises(m1.CampaignBlocked, match="invalid continuous choice"):
        run(worker=worker, reveal=reveal)
    assert exposed == [fixture[2][0].sessions[-1]]


def test_reused_worker_response_cannot_change_committed_choice(tmp_path, replay_fixture):
    from core import price_volume_agents as m1
    from core.selection.continuous import plan_replay

    data, warmup, windows, researcher, _ = replay_fixture
    windows = windows[:3]
    fixture = data, warmup, windows, researcher, plan_replay(warmup, windows, researcher)
    output, run = _runner(tmp_path, fixture)
    template = {}

    def worker(_agent, request, **_kwargs):
        result = _scripted(request)
        template.clear()
        template.update(result["response"])
        return {**result, "response": template}

    result = run(worker=worker)
    commits = m1.CampaignJournal(output).read("continuous_committed")
    assert result["commitments"] == [event["payload"] for event in commits]
    assert [event["choice"]["action"] for event in result["commitments"]] == ["ADOPT", "ABSTAIN"]
    assert run(worker=lambda *_a, **_k: pytest.fail("settled response redispatched")) == result


def test_returned_metered_worker_failure_blocks_and_does_not_retry(tmp_path, replay_fixture):
    from core import price_volume_agents as m1

    fixture = _two_windows(replay_fixture)
    output, run = _runner(tmp_path, fixture)

    def worker(_agent, request, **_kwargs):
        if request["probe_slot"] == 1:
            return {**_scripted(request), "status": "worker_failed"}
        pytest.fail("explicit worker failure did not stop dispatch")

    with pytest.raises(m1.CampaignBlocked, match="worker failed.*no retry"):
        run(worker=worker)
    journal = m1.CampaignJournal(output)
    assert len(journal.read("dispatch_intent")) == 1
    assert journal.read("worker_settled")[0]["payload"]["result"]["status"] == "worker_failed"
    assert not journal.read("continuous_probe")
    with pytest.raises(m1.CampaignBlocked, match="worker failed.*no retry"):
        run(worker=lambda *_a, **_k: pytest.fail("failed worker redispatched"))
    assert len(journal.read("dispatch_intent")) == 1


@pytest.mark.parametrize(("action", "turn"), [("ADOPT", 0), ("ABSTAIN", 0), ("KEEP", 1)])
def test_changed_effective_action_rejects_zero_threshold(tmp_path, replay_fixture, action, turn):
    from core import price_volume_agents as m1

    output, run = _runner(tmp_path, replay_fixture)

    def worker(_agent, request, **_kwargs):
        result = _scripted(request)
        if request["phase"] == "continuous_commit":
            response = result["response"]
            if request["turn"] == turn:
                if action == "ADOPT":
                    assert response["action"] == "ADOPT"
                else:
                    response.update(action=action, policy_hash=request["incumbent_policy_hash"] if turn else None)
                assert request["incumbent_entries_enabled"] == (turn == 0)
                response["prediction"]["minimum_effect"] = 0
            else:
                assert request["turn"] == 0
                response.update(action="ABSTAIN", policy_hash=None)
        return result

    with pytest.raises(m1.CampaignBlocked, match="invalid continuous choice") as error:
        run(worker=worker)
    assert isinstance(error.value.__cause__, m1.InvalidWorkerOutput)
    assert "positive threshold" in str(error.value.__cause__)
    journal = m1.CampaignJournal(output)
    assert len(journal.read("continuous_committed")) == turn
    assert len(journal.read("continuous_settled")) == turn + 1
    assert len(journal.read("dispatch_intent")) == 3 * (turn + 1)


@pytest.mark.parametrize(("metric", "threshold"), [
    ("cagr", False), ("cagr", "0"), ("cagr", float("nan")), ("cagr", float("inf")), ("cagr", -0.01),
    ("cagr", 1.01), ("max_drawdown", 2), ("closed_trades", 0.5), ("closed_trades", 1001),
])
def test_unchanged_continuous_prediction_still_rejects_invalid_threshold(metric, threshold):
    from core import price_volume_agents as m1

    with pytest.raises(m1.InvalidWorkerOutput, match="positive threshold"):
        m1._validate_prediction({
            "rationale": "Keep the incumbent.", "metric": metric, "direction": "increase",
            "minimum_effect": threshold, "prior_verdict": None,
        }, None, ["settled"], continuous=True, unchanged=True)



def test_prediction_contract_changes_are_continuous_only():
    from core import price_volume_agents as m1

    prediction = {
        "rationale": "a" * (m1.HYPOTHESIS_RATIONALE_CHARACTERS + 1), "metric": "cagr",
        "direction": "increase", "minimum_effect": 0.01, "prior_verdict": None,
    }
    m1._validate_prediction(prediction, None, ["settled"], continuous=True)
    with pytest.raises(m1.InvalidWorkerOutput):
        m1._validate_prediction(prediction, None, ["settled"])
    prediction.update(rationale="A real change needs a testable prediction.", minimum_effect=0)
    with pytest.raises(m1.InvalidWorkerOutput, match="positive threshold"):
        m1._validate_prediction(prediction, None, ["settled"], continuous=True)


def test_no_change_commitment_has_no_directional_evidence(tmp_path, replay_fixture):
    from core import price_volume_agents as m1
    from core.selection.continuous import _evaluate, _window_metrics

    data, _, windows, _, _ = replay_fixture
    output, run = _runner(tmp_path, replay_fixture)
    actions = ["ADOPT", "KEEP", "KEEP", "ABSTAIN", "ABSTAIN", "KEEP", "KEEP", "KEEP"]
    packets = {}

    def worker(agent, request, **kwargs):
        turn = request["turn"]
        if request["phase"] == "continuous_commit":
            packets[turn] = request
        result = _scripted(request)
        if request["phase"] == "continuous_commit" and turn:
            action = actions[turn]
            result["response"].update(
                action=action, policy_hash=None if action == "ABSTAIN" else request["incumbent_policy_hash"],
            )
            if turn in (1, 4):
                result["response"]["prediction"]["minimum_effect"] = 0
            elif turn == 2:
                result["response"]["prediction"]["minimum_effect"] = 1e-13
        return result

    result = run(worker=worker)
    assert [row["choice"]["action"] for row in result["commitments"]] == actions
    assert result["settlements"][0]["previous_prediction_outcome"] is None
    schedule = (PolicyActivation(windows[0].sessions[0], PolicySpec()),)
    no_change = {}
    for index, (action, commitment, receipt) in enumerate(
        zip(actions, result["commitments"], result["settlements"][1:], strict=True)
    ):
        prior = schedule
        window = windows[index + 1]
        prefix = _prefix(data, window.sessions[-1])
        schedule += (PolicyActivation(window.sessions[0], PolicySpec(**commitment["policy"]), action != "ABSTAIN"),)
        intermediate = index + 2 < len(windows)
        account = _evaluate(prefix, schedule, windows[0].sessions[0], window.sessions[-1], intermediate)
        assert receipt["portfolio"] == _window_metrics(account, window)
        outcome = receipt["previous_prediction_outcome"]
        if index in (1, 2, 4, 6, 7):
            assert (schedule[-1].policy, schedule[-1].allow_entries) == (prior[-1].policy, prior[-1].allow_entries)
            no_change[index] = outcome
        else:
            counterfactual = _evaluate(prefix, prior, windows[0].sessions[0], window.sessions[-1], intermediate)
            reference = _window_metrics(counterfactual, window)
            measured = receipt["portfolio"]
            # Changed ADOPT, first ABSTAIN, and KEEP-after-ABSTAIN really
            # compare different action schedules, even when effects are zero.
            assert outcome["signed_effects"] == {
                scenario: reference[scenario]["metrics"]["max_drawdown"] - measured[scenario]["metrics"]["max_drawdown"]
                for scenario in ("base", "stress")
            }
        if intermediate:
            packet = packets[index + 1]
            assert packet["settled_account"]["previous_prediction_outcome"] == outcome
            prior = packet["prior_decisions"][-1]
            assert prior["action"] == action
            assert prior["prediction"] == commitment["choice"]["prediction"]
            assert prior["outcome_evidence_id"] == receipt["evidence_id"]
            assert prior["hypothesis_outcome"] == outcome
            assert packet["incumbent_entries_enabled"] == (action != "ABSTAIN")
    assert no_change == {
        index: {"verdict": "inconclusive", "signed_effects": {}, "reason": "unchanged_action"}
        for index in (1, 2, 4, 6, 7)
    }
    assert len(m1.CampaignJournal(output).read("continuous_settled")) == len(windows)
    assert run(worker=lambda *a, **kw: pytest.fail("settlement redispatched")) == result


def _optional_runner(tmp_path, fixture, *, name="optional", window_count=2):
    from core.selection.continuous import plan_optional_replay, run_optional_replay

    data, warmup, windows, researcher, _ = fixture
    windows = windows[:window_count]
    plan = plan_optional_replay(warmup, windows, researcher)
    output = tmp_path / name
    scratch = tmp_path / "scratch"
    scratch.mkdir(exist_ok=True)

    def run(worker, *, reveal=None, digest=None):
        return run_optional_replay(
            output, warmup=warmup, windows=windows, researcher=researcher,
            approved_plan_sha256=digest or plan["plan_sha256"],
            reveal=reveal or (lambda end: _prefix(data, end)), scratch=scratch, fixture_worker=worker,
        )

    return output, run


def _optional_response(request, action, *, changes=None, impact="If drawdown falls, consider adopting the change."):
    evidence = request["evidence_ids"][:1]
    feedback = request["sequential_feedback"]
    if feedback and feedback["evidence_id"] not in evidence:
        evidence.append(feedback["evidence_id"])
    unchanged = (action == "KEEP" and request["incumbent_entries_enabled"]) or (
        action == "ABSTAIN" and not request["incumbent_entries_enabled"]
    )
    response = {
        "context_sha256": request["context_sha256"],
        "evidence_ids": evidence,
        "prediction": {
            "rationale": "Test if the change reduces drawdown relative to its reference.",
            "metric": "max_drawdown", "direction": "decrease",
            "minimum_effect": 0 if unchanged else 0.001,
            "prior_verdict": feedback["hypothesis_outcome"]["verdict"] if feedback else None,
        },
        "action": action,
    }
    if action == "PROBE":
        response.update(
            parent_policy_hash=request["incumbent_policy_hash"], changes=changes or {"exit_sessions": 5},
            decision_impact=impact,
        )
    elif action == "ADOPT":
        measured = next(probe for probe in request["probes"] if probe["eligible"])
        response.update(policy_hash=measured["policy_hash"])
        if measured["evidence_id"] not in evidence:
            evidence.append(measured["evidence_id"])
    else:
        response.update(policy_hash=request["incumbent_policy_hash"] if action == "KEEP" else None)
    return {
        "status": "complete", "usage": {"input_tokens": 1, "output_tokens": 1},
        "provider_cost_usd": "0", "response": response,
    }


@pytest.mark.parametrize("close, direction", [(26, 1), (17, -1)])
def test_optional_entry_feedback_matches_same_account_and_preserves_pending_order(
    tmp_path, price_volume_market_factory, close, direction,
):
    from core import price_volume_agents as m1
    from core.price_volume_episodes import ResearcherArtifact
    from core.price_volume_research import research_prefix_digest
    from core.selection.continuous import Window

    data = price_volume_market_factory(
        sessions=220,
        close_overrides={
            ("BBB", 204): 43, ("AAA", 206): 22, ("AAA", 207): 22,
            ("AAA", 208): close, ("AAA", 209): close,
        },
        volume_overrides={("BBB", 204): 1800, ("AAA", 206): 1800},
    )
    sessions = data["sessions"]
    windows = tuple(
        Window(part, research_prefix_digest(_prefix(data, part[-1]), part[-1]))
        for part in (sessions[200:205], sessions[205:210], sessions[210:215], sessions[215:220])
    )
    researcher = ResearcherArtifact.from_agent(m1.BASELINE_AGENT)
    output, run = _optional_runner(tmp_path, (data, sessions[:200], windows, researcher, None), window_count=4)
    packets = []

    def worker(_agent, request, **_):
        packets.append(request)
        return _optional_response(request, "ABSTAIN" if request["turn"] < 2 else "KEEP")

    result = run(worker)
    assert len(packets) == 3
    assert "matched_entry_feedback" not in packets[0]["settled_account"]
    prior, paused, repeated, reenabled = result["settlements"]
    assert "matched_entry_feedback" not in prior
    assert [row["matched_entry_feedback"]["factual_entries_enabled"] for row in (
        paused, repeated, reenabled,
    )] == [False, False, True]
    for packet, receipt in zip(packets[1:], (paused, repeated), strict=True):
        assert packet["settled_account"]["matched_entry_feedback"] == receipt["matched_entry_feedback"]
        assert packet["settled_account"]["evidence_id"] in packet["evidence_ids"]
        assert packet["remaining_probe_attempts"] == 2 and not packet["probes"]
    assert repeated["previous_prediction_outcome"] == {
        "verdict": "inconclusive", "signed_effects": {}, "reason": "unchanged_action",
    }

    pair = paused["matched_entry_feedback"]
    assert pair["policy_hash"] == m1.policy_hash(PolicySpec())
    assert set(pair["entries_on"]) == set(pair["entries_off"]) == {"base", "stress"}
    for scenario in ("base", "stress"):
        on, off = pair["entries_on"][scenario], pair["entries_off"][scenario]
        # Both arms execute the pending BBB buy. Only ON opens AAA.
        assert (on["buy_fills"], off["buy_fills"]) == (2, 1)
        assert off["total_return"] == paused["portfolio"][scenario]["metrics"]["total_return"]
        assert off["max_window_drawdown"] == paused["portfolio"][scenario]["metrics"]["max_drawdown"]
        assert paused["previous_prediction_outcome"]["signed_effects"][scenario] == pytest.approx(
            on["max_window_drawdown"] - off["max_window_drawdown"],
        )
        assert direction * (on["total_return"] - off["total_return"]) > 0
        fills = result["account"][scenario]["fills"]
        assert (fills[0]["ticker"], fills[0]["date"]) == ("BBB", sessions[205])
        assert not [fill for fill in fills if fill["ticker"] == "AAA"]
        assert repeated["matched_entry_feedback"]["entries_on"][scenario]["buy_fills"] == 0
    assert not m1.CampaignJournal(output).read("continuous_probe")


@pytest.mark.parametrize("fault, reason", [
    ("incomplete", "incomplete matched entry alternative"),
    ("different_history", "portfolio history changed at a boundary"),
])
def test_optional_entry_feedback_blocks_bad_alternative(
    tmp_path, replay_fixture, monkeypatch, fault, reason,
):
    from core import price_volume_agents as m1
    from core.selection import continuous

    output, run = _optional_runner(tmp_path, replay_fixture, window_count=3)
    original = continuous._evaluate

    def evaluate(data, schedule, start, end, boundary):
        rows = original(data, schedule, start, end, boundary)
        if len(schedule) == 2 and not schedule[-1].allow_entries:
            if fault == "incomplete":
                rows["stress"]["status"] = "incomplete"
            else:
                rows["stress"]["daily_equity"][0]["equity"] += 1
        return rows

    monkeypatch.setattr(continuous, "_evaluate", evaluate)

    def worker(_agent, request, **_):
        assert request["turn"] == 0, "bad feedback must not dispatch"
        return _optional_response(request, "KEEP")

    with pytest.raises(m1.CampaignBlocked, match=reason):
        run(worker)
    journal = m1.CampaignJournal(output)
    assert len(journal.read("dispatch_intent")) == len(journal.read("continuous_settled")) == 1


@pytest.mark.parametrize("probes", [0, 1, 2])
def test_optional_research_calls_only_for_probes_requested(tmp_path, replay_fixture, probes):
    from core import price_volume_agents as m1

    output, run = _optional_runner(tmp_path, replay_fixture)
    packets = []

    def worker(_agent, request, **_):
        step = len(packets)
        packets.append(request)
        assert request["remaining_probe_attempts"] == 2 - step
        assert len(request["probes"]) == step
        assert request["phase"] == ("continuous_commit" if step == 2 else "continuous_optional")
        assert request["probe_slot"] == (None if step == 2 else step + 1)
        if step == 0:
            if probes == 0:
                return _optional_response(request, "KEEP")
            # The longer breakout fails the activity guard in this fixture.
            return _optional_response(request, "PROBE", changes={"breakout_sessions": 40} if probes == 2 else None)
        receipt = request["probes"][-1]
        assert receipt["status"] == "measured"
        assert receipt["evidence_id"] in request["evidence_ids"]
        assert request["sequential_feedback"]["evidence_id"] == receipt["evidence_id"]
        if receipt["eligible"]:
            return _optional_response(request, "ADOPT")
        return _optional_response(request, "PROBE")

    result = run(worker)
    journal = m1.CampaignJournal(output)
    assert result["commitments"][0]["choice"]["action"] == ("ADOPT" if probes else "KEEP")
    assert len(journal.read("continuous_probe")) == probes
    assert len(journal.read("continuous_committed")) == 1
    assert len(packets) == probes + 1
    for kind in ("reserved", "dispatch_intent", "worker_settled", "continuous_worker_receipt"):
        assert len(journal.read(kind)) == probes + 1
    if probes == 0:
        assert result["account"] == result["fixed_p0"]
        assert result["settlements"][1]["previous_prediction_outcome"]["verdict"] == "inconclusive"
    assert run(lambda *a, **k: pytest.fail("settled decision redispatched")) == result


@pytest.mark.parametrize("first", ["invalid", "duplicate"])
def test_optional_invalid_and_duplicate_attempts_spend_slots(tmp_path, replay_fixture, first):
    from core import price_volume_agents as m1

    output, run = _optional_runner(tmp_path, replay_fixture)

    def worker(_agent, request, **_):
        if request["phase"] == "continuous_commit":
            assert request["remaining_probe_attempts"] == 0
            statuses = ("invalid", "measured") if first == "invalid" else ("measured", "duplicate")
            assert tuple(probe["status"] for probe in request["probes"]) == statuses
            skipped = next(probe for probe in request["probes"] if probe["status"] != "measured")
            assert "metrics" not in skipped
            return _optional_response(request, "KEEP")
        impact = "" if request["probe_slot"] == 1 and first == "invalid" else "May favor this over keeping."
        return _optional_response(request, "PROBE", impact=impact)

    assert run(worker)["status"] == "complete"
    assert len(m1.CampaignJournal(output).read("dispatch_intent")) == 3


@pytest.mark.parametrize("invalid", ["third_probe", "unmeasured_adopt", "future_citation", "stale_context"])
def test_optional_blocks_invalid_commit_before_next_reveal(tmp_path, replay_fixture, invalid):
    from core import price_volume_agents as m1

    output, run = _optional_runner(tmp_path, replay_fixture)
    data, _, windows, _, _ = replay_fixture

    def worker(_agent, request, **_):
        if invalid == "third_probe":
            return _optional_response(request, "PROBE")
        result = _optional_response(request, "KEEP")
        if invalid == "unmeasured_adopt":
            result["response"].update(action="ADOPT", policy_hash="1" * 64)
        elif invalid == "future_citation":
            result["response"]["evidence_ids"].append("window:1:settled")
        else:
            result["response"]["context_sha256"] = "0" * 64
        return result

    def reveal(end):
        assert end == windows[0].sessions[-1]
        return _prefix(data, end)

    with pytest.raises(m1.CampaignBlocked, match="invalid continuous choice"):
        run(worker, reveal=reveal)
    journal = m1.CampaignJournal(output)
    assert len(journal.read("dispatch_intent")) == (3 if invalid == "third_probe" else 1)
    assert not journal.read("continuous_committed")


@pytest.mark.parametrize("event", ["continuous_probe", "continuous_committed", "matched_settlement"])
def test_optional_restarts_from_durable_branch_without_redispatch(tmp_path, monkeypatch, replay_fixture, event):
    from core import price_volume_agents as m1

    window_count = 3 if event == "matched_settlement" else 2
    output, run = _optional_runner(tmp_path, replay_fixture, window_count=window_count)
    original = m1.CampaignJournal.append
    seen_slots = []

    def crash(self, event_type, payload):
        result = original(self, event_type, payload)
        if event_type == event or (
            event == "matched_settlement" and event_type == "continuous_settled" and "matched_entry_feedback" in payload
        ):
            raise InterruptedError("after durable record")
        return result

    def worker(_agent, request, **_):
        seen_slots.append(request["probe_slot"])
        if request["turn"] > 0:
            return _optional_response(request, "KEEP")
        return _optional_response(request, "PROBE" if request["probe_slot"] == 1 else "ADOPT")

    with monkeypatch.context() as patch:
        patch.setattr(m1.CampaignJournal, "append", crash)
        with pytest.raises(InterruptedError, match="after durable"):
            run(worker)
    result = run(worker)
    baseline, uninterrupted = _optional_runner(
        tmp_path, replay_fixture, name="optional-baseline", window_count=window_count,
    )
    assert seen_slots == ([1, 2, 1] if event == "matched_settlement" else [1, 2])
    assert result == uninterrupted(worker)
    assert m1.CampaignJournal(output).read() == m1.CampaignJournal(baseline).read()


def test_optional_ambiguous_second_intent_never_retries(tmp_path, replay_fixture):
    from core import price_volume_agents as m1

    output, run = _optional_runner(tmp_path, replay_fixture)

    def crash(_agent, request, **_):
        if request["probe_slot"] == 2:
            raise KeyboardInterrupt("after second intent")
        return _optional_response(request, "PROBE")

    with pytest.raises(KeyboardInterrupt, match="second intent"):
        run(crash)
    with pytest.raises(m1.UncertainDispatch, match="never redispatch"):
        run(lambda *a, **k: pytest.fail("ambiguous decision redispatched"))
    journal = m1.CampaignJournal(output)
    assert len(journal.read("dispatch_intent")) == 2
    assert len(journal.read("continuous_probe")) == 1
    assert not journal.read("continuous_committed")


def test_optional_requests_are_invariant_to_later_changes(tmp_path, replay_fixture):
    from dataclasses import replace

    from core import price_volume_agents as m1
    from core.price_volume_research import research_prefix_digest

    data, warmup, windows, researcher, fixed_plan = replay_fixture
    windows = windows[:3]
    future = _prefix(data, windows[-1].sessions[-1])
    rows = future["bars"]["date"] == windows[-1].sessions[-1]
    future["bars"].loc[rows, "volume"] *= 2
    changed = (*windows[:-1], replace(
        windows[-1], prefix_sha256=research_prefix_digest(future, windows[-1].sessions[-1]),
    ))

    def worker(_agent, request, **_):
        if request["turn"] > 0:
            assert "matched_entry_feedback" in request["settled_account"]
            return _optional_response(request, "KEEP")
        return _optional_response(request, "PROBE" if request["probe_slot"] == 1 else "ADOPT")

    left, run_left = _optional_runner(tmp_path, replay_fixture, window_count=3)
    right, run_right = _optional_runner(
        tmp_path, (future, warmup, changed, researcher, fixed_plan), name="optional-future", window_count=3,
    )
    original, altered = run_left(worker), run_right(worker)
    assert original["plan_sha256"] != altered["plan_sha256"]
    assert original["commitments"] == altered["commitments"]
    assert original["settlements"][:-1] == altered["settlements"][:-1]
    assert original["settlements"][-1]["input_prefix_sha256"] != altered["settlements"][-1]["input_prefix_sha256"]
    assert m1.CampaignJournal(left).read("dispatch_intent") == m1.CampaignJournal(right).read("dispatch_intent")


def test_optional_plan_is_separate_and_has_no_paid_route(tmp_path, replay_fixture):
    from core import price_volume_agents as m1
    from core.selection.continuous import _run_locked, plan_optional_replay

    _, warmup, windows, researcher, fixed = _two_windows(replay_fixture)
    plan = plan_optional_replay(warmup, windows, researcher)
    assert plan["max_probe_attempts_per_decision"] == fixed["probes_per_decision"] == 2
    assert plan["max_dispatches"] == fixed["max_dispatches"] == 3
    assert plan["max_provider_cost_usd"] == fixed["max_provider_cost_usd"] == "0"
    assert plan["plan_sha256"] != fixed["plan_sha256"]
    output, run = _optional_runner(tmp_path, replay_fixture)

    def forbidden(*_a, **_k):
        pytest.fail("work started before approval and mode checks")

    with pytest.raises(m1.CampaignBlocked, match="approved digest"):
        run(forbidden, reveal=forbidden, digest=fixed["plan_sha256"])
    with pytest.raises(m1.CampaignBlocked, match="offline fixture only"):
        _run_locked(
            output, plan, warmup, windows, researcher, plan["plan_sha256"], forbidden, forbidden,
            tmp_path / "scratch", approval={},
        )
    assert not output.exists()
