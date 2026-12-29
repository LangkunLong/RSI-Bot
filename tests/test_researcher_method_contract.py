"""Public synthetic controls; private archive replay tests are not distributed."""

import copy
from zipfile import ZipFile

import pytest

from core.researcher_method_contract import (
    H,
    J,
    Block,
    assess,
    author_response_schema,
    canonical,
    context,
    read_archive,
    REVIEW_NOTICE,
)

ROOT = "0" * 64
R0 = "d8ade1c65898d20fa7dc39fe3276b14c54d9a2d3c3ba8073b36577d4c11cf0d9"


@pytest.fixture
def packet():
    return {
        "task": "D1",
        "parent_sha256": R0,
        "immutable_protocol": {"allowed": ["PROBE", "KEEP"]},
        "method": {"instruction": "Compare evidence. Stale example: 2001, -8%.", "research_notes": ""},
        "development_memory": [{"evidence_id": "D1:settled:1:abc", "date": "2021-03-01", "cagr": -0.123456}],
    }


def draft(p, *, before="Compare evidence.", after="Compare drawdown under both cost assumptions."):
    return {
        "outcome": "PROPOSE",
        "packet_sha256": H(p),
        "parent_sha256": p["parent_sha256"],
        "edits": [{"field": "instruction", "before": before, "after": after}],
        "evidence_ids": [p["development_memory"][0]["evidence_id"]],
        "rationale": "This audit note may retain episode facts; 2021-03-01 drawdown and CAGR -0.123456.",
        "expected_observable_difference": "The author explicitly distinguishes the two cost scenarios.",
    }


def review(p, request, *, verdict="method_only", reason=None):
    pending = assess(p, request)
    assert pending["disposition"] == "semantic_review_required"
    assert pending["candidate"] is None
    return {**pending["review_target"], "verdict": verdict, "reason": reason}


def test_neutral_method_independent_receipt_and_no_audit_in_method(packet):
    r = draft(packet)
    result = assess(packet, r, review(packet, r))
    assert result["disposition"] == "method_candidate_offline"
    assert result["retained"] == R0
    assert "drawdown" in result["candidate"]["instruction"]
    assert "2021-03-01" not in canonical(result["candidate"]).decode()
    assert packet["method"]["instruction"] == "Compare evidence. Stale example: 2001, -8%."
    assert not ({"dispatch", "authority", "adopt"} & set(result))


def test_deleting_stale_numeric_example_is_not_scope_rejection(packet):
    r = draft(packet, before=" Stale example: 2001, -8%.", after="")
    result = assess(packet, r, review(packet, r))
    assert result["candidate"]["instruction"] == "Compare evidence."


def test_relabeling_episodes_separates_method_from_private_memory(packet):
    other = copy.deepcopy(packet)
    other["task"] = "D2"
    other["development_memory"] = [{"evidence_id": "D2:settled:1:def", "date": "2023-04-05", "cagr": 0.987654}]
    a, b = draft(packet), draft(other)
    info_a, info_b = assess(packet, a, review(packet, a)), assess(other, b, review(other, b))
    assert info_a["candidate_sha256"] == info_b["candidate_sha256"]
    assert info_a["packet_sha256"] != info_b["packet_sha256"]
    assert assess(other, a)["disposition"] == "stale_or_wrong_scope"
    assert assess(other, b, review(packet, a))["disposition"] == "review_mismatch"


def test_no_change_is_valid_and_keeps_parent(packet):
    r = draft(packet)
    r.update(outcome="NO_CHANGE", edits=[], evidence_ids=[], expected_observable_difference="")
    outcome = assess(packet, r)
    assert outcome["disposition"] == "no_change" and outcome["candidate"] is None
    r["expected_observable_difference"] = "Contradiction"
    assert assess(packet, r)["disposition"] == "invalid_no_change"


@pytest.mark.parametrize("fact", ["2021-03-01", "-0.123456", "D1:settled:1:abc"])
def test_copied_historical_fact_rejects_even_with_fixture_receipt(packet, fact):
    r = draft(packet, after=f"Always remember {fact}.")
    assert assess(packet, r, {})["disposition"] == "copied_case_memory"


def test_trade_prescription_rejected_semantically_not_by_lexicon(packet):
    r = draft(packet, after="Never close any position.")
    rejected = assess(packet, r, review(packet, r, verdict="reject", reason="fixed_trading_action"))
    assert rejected["disposition"] == "semantic_fixed_trading_action" and rejected["candidate"] is None
    conservative = draft(packet, after="Favor experiments that identify a consistent comparator.")
    assert assess(packet, conservative, review(packet, conservative))["disposition"] == "method_candidate_offline"


def test_gates_do_not_accept_unbound_edits_or_foreign_evidence(packet):
    for ids in [["Q1:settled:2:a"], [packet["development_memory"][0]["evidence_id"]] * 2]:
        r = draft(packet)
        r["evidence_ids"] = ids
        assert assess(packet, r)["disposition"] == "unbound_evidence"
    r = draft(packet)
    r["edits"][0]["field"] = "immutable_protocol"
    assert assess(packet, r)["disposition"] == "invalid_edit"
    r = draft(packet)
    bound = review(packet, r)
    r["rationale"] += " altered"
    assert assess(packet, r, bound)["disposition"] == "review_mismatch"
    r = draft(packet)
    bound = review(packet, r)
    assert assess(packet, r, bound, {bound["method_sha256"]})["disposition"] == "duplicate_method"
    assert assess(packet, {**r, "dispatch": "attempt"})["disposition"] == "invalid_shape"


def test_schema_seals_packet_parent_and_development_evidence(packet):
    schema = author_response_schema(packet)
    props = schema["properties"]
    assert schema["additionalProperties"] is False
    assert props["packet_sha256"]["enum"] == [H(packet)]
    assert props["parent_sha256"]["enum"] == [R0]
    assert props["evidence_ids"]["items"]["enum"] == ["D1:settled:1:abc"]
    assert props["edits"]["items"]["properties"]["field"]["enum"] == ["instruction", "research_notes"]


def test_untrusted_archive_and_json_fail_closed(tmp_path):
    a = tmp_path / "fake.zip"
    with ZipFile(a, "w") as z:
        z.writestr("manifest.json", '{"malformed":"broken"}')
        z.writestr("malformed", "content")
    with pytest.raises(Block, match="archive pin"):
        read_archive(a, "0" * 64)
    with pytest.raises(Block, match="manifest hash"):
        read_archive(a, H(a.read_bytes()))
    with pytest.raises(Block, match="non-development"):
        context(a, H(a.read_bytes()), ROOT, "Q1", b"")
    with pytest.raises(Block, match="duplicate"):
        J('{"x":0,"x":1}')
    with pytest.raises(Block, match="nonfinite"):
        J('{"x":NaN}')


def test_paraphrased_historical_claim_needs_semantic_rejection(packet):
    r = draft(
        packet, after="The old early spring episode lost roughly one eighth annually; assume that always applies."
    )
    pending = assess(packet, r)
    assert pending["disposition"] == "semantic_review_required"
    assert pending["candidate"] is None
    rejected = assess(packet, r, review(packet, r, verdict="reject", reason="task_memorization"))
    assert rejected["disposition"] == "semantic_task_memorization"
    assert rejected["candidate"] is None
    assert "not authenticated approval" in REVIEW_NOTICE


