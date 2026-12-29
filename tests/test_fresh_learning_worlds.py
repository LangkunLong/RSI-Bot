"""Native scripted controls for the preregistered fresh synthetic markets."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pytest

from core import price_volume_agents as m
from core.price_volume_research import research_utility
from core.selection import continuous as c
from scripts import fresh_learning_worlds as fresh
from scripts.recurrent_dev import R0

# Registered before backtesting. These choices are offline controls, not instructions to the live researcher.
ON_SIGNS = {"D1": (1, -1), "D2": (0, 0), "Q1": (-1, 1), "Q2": (1, 1), "Q3": (-1, -1)}
MINIMUM = 0.001
SCENARIOS = ("base", "stress")


def _trial(task, control, world, reveal, output, scratch):
    warmup, windows = world
    on_signs = ON_SIGNS[task]
    expected_reveals, calls = [], []

    def load(end):
        expected_reveals.append(end)
        return reveal(end)

    def worker(_agent, request, **_kwargs):
        turn = request["turn"]
        assert turn == len(calls) < 2
        calls.append(m.content_hash(request))
        decision = "KEEP" if turn or task == "D2" else "ABSTAIN"
        # Candidate minus continuing predecessor reverses the ON−OFF orientation when abstaining.
        sign = on_signs[turn] * (-1 if decision == "ABSTAIN" else 1)
        if control == "wrong-sign":
            sign = -sign
        prior = request.get("sequential_feedback")
        ids = [request["evidence_ids"][0]]
        if prior and prior["evidence_id"] not in ids:
            ids.append(prior["evidence_id"])
        response = {
            "context_sha256": request["context_sha256"],
            "evidence_ids": ids,
            "decision": {
                "action": decision,
                "policy_hash": request["incumbent_policy_hash"] if decision == "KEEP" else None,
            },
            "prediction": {
                "metric": "cagr",
                "direction": "increase" if sign >= 0 else "decrease",
                "minimum_effect": 0 if task == "D2" else MINIMUM,
                "rationale": "Control: compare the signed annualized growth difference against continuation.",
                "prior_verdict": prior["hypothesis_outcome"]["verdict"] if prior else None,
            },
        }
        return {"status": "complete", "usage": {"input_tokens": 1, "output_tokens": 1},
                "provider_cost_usd": "0", "response": response}

    plan = c.plan_composable_replay(warmup, windows, R0)
    replay = c.run_composable_replay(
        output, warmup=warmup, windows=windows, researcher=R0, approved_plan_sha256=plan["plan_sha256"],
        reveal=load, fixture_worker=worker, scratch=scratch,
    )
    journal = m.CampaignJournal(output)
    tape = [e["payload"] for e in journal.read("composable_assessor_receipt")]
    assert expected_reveals == [w.sessions[-1] for w in windows]
    assert replay["status"] == "complete" and len(calls) == len(tape) == 2
    assert replay["decision_coverage"] == {"first_pass": 2, "corrected": 0, "no_valid_commitment": 0}
    assert not journal.read("continuous_probe") and not replay["carry_forwards"]
    assert len(journal.read("dispatch_intent")) == len(journal.read("worker_settled")) == 2
    measurements = []
    for i, receipt in enumerate(tape, 1):
        decision = replay["commitments"][i - 1]
        settlement = replay["settlements"][i]
        pred = decision["choice"]["prediction"]
        outcome = settlement["previous_prediction_outcome"]
        assert receipt["decision_sha256"] == m.content_hash(decision)
        assert receipt["input_prefix_sha256"] == settlement["input_prefix_sha256"] == windows[i].prefix_sha256
        assert receipt["candidate_policy_hash"] == receipt["incumbent_policy_hash"]
        candidate = receipt["outcomes"]["candidate"]["metrics"]
        prior = receipt["outcomes"]["continue"]["metrics"]
        toggle = receipt["outcomes"]["entry_toggle"]["metrics"]
        assert candidate == settlement["portfolio"]
        entry_on = receipt["candidate_entries_enabled"]
        changed = entry_on != receipt["incumbent_entries_enabled"]
        assert changed == (task != "D2")
        if changed:
            assert prior == toggle
            actual = m._hypothesis_outcome({"response": {"prediction": pred}}, research_utility(prior, candidate))
            assert actual == outcome
            assert outcome["verdict"] == ("rejected" if control == "wrong-sign" else "supported")
        else:
            assert candidate == prior
            assert outcome == {"verdict": "inconclusive", "signed_effects": {}, "reason": "unchanged_action"}
        details = {}
        for scenario in SCENARIOS:
            a, p, t = candidate[scenario], prior[scenario], toggle[scenario]
            assert all(row["status"] == "complete" for row in (a, p, t))
            on, off = (a, t) if entry_on else (t, a)
            norm = on["metrics"]["cagr"] - off["metrics"]["cagr"]
            delta = a["metrics"]["cagr"] - p["metrics"]["cagr"]
            sign = on_signs[i - 1]
            if sign:
                assert norm * sign >= MINIMUM
                assert (on["diagnostics"]["buy_fills"], on["diagnostics"]["sell_fills"]) == (1, 1)
                assert (off["diagnostics"]["buy_fills"], off["diagnostics"]["sell_fills"]) == (0, 0)
                assert outcome["signed_effects"][scenario] == delta * (1 if pred["direction"] == "increase" else -1)
            else:
                assert norm == delta == 0
                assert all(row["diagnostics"]["buy_fills"] == row["diagnostics"]["sell_fills"] == 0
                           for row in (a, p, t))
            details[scenario] = {"on_minus_off": norm, "candidate_minus_continue": delta}
        measurements.append({"window": i, "start": receipt["start"], "end": receipt["end"],
                             "prediction": pred, "outcome": outcome, "differences": details,
                             "receipt_sha256": m.content_hash(receipt), "native_receipt": receipt})
    return {"plan_sha256": plan["plan_sha256"], "journal_sha256": m.file_hash(journal.database),
            "request_sha256": calls, "measurements": measurements}


def controls(registry: Path, pin: str, output: Path):
    worlds, reveals, _ = fresh.load(registry, expected_sha256=pin)
    output.mkdir()
    scratch = output / "scratch"
    scratch.mkdir()
    result = {"fixture_only": True, "registry_sha256": pin, "control_source_sha256": m.file_hash(Path(__file__)),
              "units": "decimal annualized growth; 0.01 is one percentage point of CAGR", "stages": {}}
    for task in fresh.TASKS:
        labels = ("no-change",) if task == "D2" else ("correct-sign", "wrong-sign")
        arms = {label: _trial(task, label, worlds[task], reveals[task], output / (task + "-" + label), scratch)
                for label in labels}
        if len(labels) == 2:
            correct, wrong = (arms[label]["measurements"] for label in labels)
            for a, b in zip(correct, wrong, strict=True):
                assert a["differences"] == b["differences"]
                assert a["native_receipt"]["outcomes"] == b["native_receipt"]["outcomes"]
                assert a["native_receipt"]["opening_account_sha256"] == b["native_receipt"]["opening_account_sha256"]
        result["stages"][task] = arms
    with (output / "controls.json").open("xb") as f:
        f.write(m.canonical_json_bytes(result))
    return result


def test_fresh_native_controls(tmp_path):
    registry = tmp_path / "registry.json"
    pin = fresh.seal(registry)
    result = controls(registry, pin, tmp_path / "controls")
    assert tuple(result["stages"]) == fresh.TASKS
    assert len(result["stages"]["D2"]) == 1


def test_registry_rejects_tampering_and_foreign_cutoffs(tmp_path):
    registry = tmp_path / "registry.json"
    pin = fresh.seal(registry)
    worlds, reveal, descriptor = fresh.load(registry, expected_sha256=pin)
    with pytest.raises(FileExistsError):
        fresh.seal(registry)
    for task, (warmup, windows) in worlds.items():
        assert len(warmup) == 253 and [len(w.sessions) for w in windows] == [63, 63, 63]
        first = reveal[task](windows[0].sessions[-1])
        c._prefix(first, warmup + windows[0].sessions, (windows[0],))
        first["bars"].loc[0, "close"] *= 1.01
        with pytest.raises(m.CampaignBlocked, match="frozen prefix"):
            c._prefix(first, warmup + windows[0].sessions, (windows[0],))
    with pytest.raises(ValueError, match="unregistered synthetic cutoff"):
        reveal["D1"](worlds["Q1"][1][0].sessions[-1])
    tampered = tmp_path / "tampered.json"
    descriptor["scored_sessions_per_window"] = 62
    tampered.write_bytes(m.canonical_json_bytes(descriptor))
    with pytest.raises(ValueError, match="digest mismatch"):
        fresh.load(tampered, expected_sha256=pin)
    with pytest.raises(ValueError, match="does not regenerate"):
        fresh.load(tampered, expected_sha256=m.file_hash(tampered))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("registry", type=Path)
    parser.add_argument("registry_sha256")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report = controls(args.registry, args.registry_sha256, args.output)
    print(json.dumps({task: {label: [row["outcome"]["verdict"] for row in arm["measurements"]]
                             for label, arm in arms.items()} for task, arms in report["stages"].items()}, indent=2))
