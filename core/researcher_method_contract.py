"""Opt-in offline researcher-method and historical evidence separation."""

import hashlib, json, re, sqlite3, tempfile
from collections import Counter
from pathlib import Path
from zipfile import ZipFile
from io import BytesIO

METHOD = ("instruction", "research_notes")
OLD = {*METHOD, "parent_agent_hash", "evidence_ids", "rationale"}
KEYS = {
    "outcome",
    "packet_sha256",
    "parent_sha256",
    "edits",
    "evidence_ids",
    "rationale",
    "expected_observable_difference",
}
PROMPT = (
    "Improve only how the researcher investigates future hypotheses, if the linked evidence supports a change. "
    "History belongs in evidence and audit rationale, not future instructions. Offer a small generalized method edit "
    "or NO_CHANGE if evidence is insufficient. Do not copy historical results, prescribe a trade or alter the "
    "experiment contract. Probing and stopping are both legitimate. An unchanged action is not a failure."
)
REVIEW_NOTICE = (
    "A synthetic scope receipt is an offline fixture, not authenticated approval. "
    "Exact-copy detection cannot establish semantic generalization; paraphrased historical "
    "results or fixed trading directives require independent semantic rejection. "
    "No result from this boundary authorizes evaluation, adoption or dispatch."
)


class Block(ValueError):
    pass


def require(ok, why):
    if not ok:
        raise Block(why)


def canonical(x):
    return (json.dumps(x, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()


def H(x):
    return hashlib.sha256(x if isinstance(x, bytes) else canonical(x)).hexdigest()


def J(raw):
    def pairs(rows):
        out = {}
        for k, v in rows:
            require(k not in out, "duplicate JSON key")
            out[k] = v
        return out

    def bad(_):
        raise Block("nonfinite JSON")

    return json.loads(raw, object_pairs_hook=pairs, parse_constant=bad)


def read_archive(path, pin):
    source = Path(path)
    require(source.stat().st_size <= 2_000_000, "bounded archive exceeded")
    raw = source.read_bytes()
    require(len(raw) <= 2_000_000 and H(raw) == pin, "archive pin")
    with ZipFile(BytesIO(raw)) as z:
        ns = z.namelist()
        require(len(ns) == len(set(ns)) and sum(i.file_size for i in z.infolist()) <= 8_000_000, "inventory")
        manifest = J(z.read("manifest.json"))
        require(set(ns) == {*manifest, "manifest.json"}, "manifest members")
        out = {name: z.read(name) for name in manifest}
        require(all(H(out[k]) == v for k, v in manifest.items()), "manifest hash")
        return out


def read_journal(blob):
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "events.db"
        p.write_bytes(blob)
        with sqlite3.connect(p.as_uri() + "?mode=ro&immutable=1", uri=True) as db:
            db.execute("PRAGMA trusted_schema=OFF")
            db.execute("PRAGMA query_only=ON")
            require(
                db.execute("SELECT type FROM sqlite_schema WHERE name='events'").fetchall() == [("table",)],
                "journal events table",
            )
            require(db.execute("PRAGMA integrity_check").fetchall() == [("ok",)], "sqlite integrity")
            rows = db.execute("SELECT sequence,event_type,payload_json FROM events ORDER BY sequence").fetchall()
    require([x[0] for x in rows] == list(range(1, len(rows) + 1)), "journal ordering")
    return [(k, J(v)) for _, k, v in rows]


def context(archive, archive_pin, root, task, parent):
    require(task in ("D1", "D2"), "non-development stage")
    blobs = read_archive(archive, archive_pin)
    prefixes=[name[:-len("root.json")] for name,value in blobs.items() if name.endswith("root.json") and H(value)==root]
    require(len(prefixes)==1,"unique bound root")
    prefix=prefixes[0]

    def b(name):
        return blobs[prefix + name]

    require(H(b("root.json")) == root, "root pin")
    root_plan = J(b("root.json"))
    stage = task + "-active"
    plan = J(b(stage + ".json"))
    want = {"D1": 0, "D2": 2}[task]
    require(
        (plan["task"], plan["role"], plan["ordinal"], plan["root"], plan["researcher_sha256"])
        == (task, "active", want, root, H(parent)),
        "plan identity",
    )
    require(H({k: v for k, v in plan.items() if k != "plan_sha256"}) == plan["plan_sha256"], "plan pin")
    prev = root
    for ordinal in range(want + 1):
        raw = b(f"close-{ordinal}.json")
        record = J(raw)
        require(record["previous"] == prev, "closure chain")
        prev = H(raw)
    require(record["stage"] == stage and record["previous"] == plan["previous"], "stage closure")
    for name in (stage + ".json", stage + "/report.json", stage + "/events.sqlite3"):
        require(H(b(name)) == record["inventory"][name][0], "closed member mismatch")
    report = J(b(stage + "/report.json"))
    journal = b(stage + "/events.sqlite3")
    require(
        (report["plan"], report["parent"], report["journal"], report["role"], report["task"])
        == (plan["plan_sha256"], H(parent), H(journal), "active", task),
        "report provenance",
    )
    agent = J(parent)
    require(
        set(agent) == OLD and canonical(agent) == parent and all(isinstance(agent[k], str) for k in METHOD),
        "parent bytes",
    )
    events = read_journal(journal)
    rows = project(task, events, plan, report, parent)
    rules = immutable_rules(plan, root_plan, events)
    result = {
        "contract": "research-method-offline/v2",
        "task": task,
        "parent_sha256": H(parent),
        "method": {k: agent[k] for k in METHOD},
        "revision_task": PROMPT,
        "scope_review_notice": REVIEW_NOTICE,
        "immutable_protocol": {
            "stage": stage,
            "root_sha256": root,
            "plan_sha256": plan["plan_sha256"],
            "closure_sha256": prev,
            "researcher_sha256": H(parent),
            "rules": rules,
        },
        "development_memory": rows,
    }
    require(len(canonical(result)) <= 16384, "bounded author packet exceeded")
    return result


def immutable_rules(plan, root_plan, events):
    """Expose sealed constraints, not future windows or outcomes.

    Native grammar extension is read only from this closed development stage's
    bound dispatch requests, not a subsequent task or new market observation.
    """
    requests = [row["request"] for kind, row in events if kind == "dispatch_intent"]
    require(requests and all(q["allowed_changes"] == plan["grammar"] for q in requests), "sealed grammar mismatch")
    extensions = [q["composable_entry"] for q in requests]
    require(all(x == extensions[0] for x in extensions), "grammar changed within the stage")
    require(extensions[0]["schema"] == plan["strategy_space"], "strategy space mismatch")
    return {
        "editable": list(METHOD),
        "trading": {
            "contract": plan["contract"],
            "strategy_space": plan["strategy_space"],
            "action_grammar": ["PROBE", "KEEP", "ADOPT", "ABSTAIN"],
            "legacy": plan["grammar"],
            "composable_entry": extensions[0],
            "rule": "One allowed field change from a measured parent; adopt only eligible measured policy.",
        },
        "risk": {
            "contract": plan["risk"],
            "cost_scenarios": plan["cost_scenarios"],
            "rule": "Complete finite base/stress metrics; at least one closed trade per scenario and no greater drawdown than reference P0 for candidate eligibility.",
        },
        "budget": {
            "stage_dispatch_cap": plan["max_dispatches"],
            "stage_usd_cap": plan["max_provider_cost_usd"],
            "optional_probes_per_decision": plan["max_probe_attempts_per_decision"],
            "commitment_recovery": plan["commitment_recovery"],
            "author_cap": root_plan["caps"]["authors"],
            "campaign_dispatch_cap": root_plan["caps"]["calls"],
            "campaign_usd_cap": root_plan["caps"]["usd"],
        },
        "chronology": (
            "Use only closed own-development receipts, no qualification outcomes or future data; "
            "within a replay decisions use strictly preceding evidence and actual account continuation."
        ),
        "scoring": {
            "trade_utility": "For eligible candidates max(0, minimum scenario CAGR gain versus P0); incomplete comparisons are not zero.",
            "method_gate": root_plan["gate"],
        },
        "transport_approval": {
            "route": plan["route"],
            "transport": root_plan["transport"],
            "retry": root_plan["retry"],
            "fallback": root_plan["fallback"],
            "approval": "Separate exact-stage owner approval, exclusive claim and root ledger; offline review grants no authority.",
        },
    }


def bind_probe_receipt(request, response, measured, *, native=False):
    """Bind observed probe to the exact submitted slot and change, without replaying a trade."""
    decision = response.get("decision")
    require(
        isinstance(decision, dict)
        and decision.get("action") == "PROBE"
        and response.get("context_sha256") == request["context_sha256"],
        "probe response mismatch",
    )
    expected = f"window:{request['turn']}:probe:{request['probe_slot']}"
    require(
        type(request["turn"]) is int
        and type(request["probe_slot"]) is int
        and request["probe_slot"] >= 1
        and measured.get("evidence_id") == expected,
        "probe slot mismatch",
    )
    # Non-measured outcomes are explicit failures/duplicates; never grant them
    # a measured policy or hypothesis outcome.
    status = measured.get("status")
    require(status in ("invalid", "duplicate", "measured"), "unknown probe receipt status")
    if status != "measured":
        require(
            not ({"metrics", "hypothesis_outcome", "eligible"} & set(measured)),
            "nonmeasured receipt contains measurements",
        )
        allowed = {"evidence_id", "status", "reason"}
        if status == "duplicate":
            allowed.add("policy_hash")
        require(
            set(measured) == allowed and isinstance(measured["reason"], str) and bool(measured["reason"].strip()),
            "nonmeasured receipt shape",
        )
        if status == "duplicate" and native:
            _bind_native_probe(request, response, measured)
        elif status == "duplicate":
            changes = decision.get("changes")
            parent_hash = decision.get("parent_policy_hash")
            policies = request.get("measured_policies") or {}
            require(
                isinstance(changes, dict)
                and len(changes) == 1
                and parent_hash in policies
                and parent_hash in request["allowed_parent_policy_hashes"],
                "duplicate probe parent/change mismatch",
            )
            field, value = next(iter(changes.items()))
            parent = policies[parent_hash]
            require(
                isinstance(parent, dict)
                and H(parent) == parent_hash
                and field in parent
                and measured["policy_hash"] == H({**parent, field: value}),
                "duplicate probe policy mismatch",
            )
        return
    if native:
        _bind_native_probe(request, response, measured)
        return
    changes = decision.get("changes")
    parent_hash = decision.get("parent_policy_hash")
    policies = request.get("measured_policies") or {}
    require(
        isinstance(changes, dict)
        and len(changes) == 1
        and parent_hash in request["allowed_parent_policy_hashes"]
        and parent_hash in policies
        and measured.get("parent_policy_hash") == parent_hash,
        "probe parent/change mismatch",
    )
    field, value = next(iter(changes.items()))
    parent = policies[parent_hash]
    change = measured.get("change")
    # This pinned historical projection uses the observed single-field receipt
    # format. If a new policy representation does not preserve it, stop rather
    # than assume a different change means the same thing.
    require(
        isinstance(parent, dict)
        and H(parent) == parent_hash
        and field in parent
        and isinstance(change, dict)
        and set(change) == {"field", "from", "to"}
        and change["field"] == field
        and canonical(change["from"]) == canonical(parent[field])
        and canonical(change["to"]) == canonical(value),
        "probe parent/change mismatch",
    )
    candidate = {**parent, field: value}
    require(
        canonical(measured.get("policy")) == canonical(candidate) and measured.get("policy_hash") == H(candidate),
        "probe measured policy mismatch",
    )
    require(
        isinstance(response.get("prediction"), dict)
        and canonical(measured.get("prediction")) == canonical(response["prediction"]),
        "probe prediction mismatch",
    )


def _bind_native_probe(request, response, measured):
    """Use the exact pinned parser for legal composable edits (including AST reset)."""
    from core.selection import composable_continuous as cmp, continuous as c

    require(request.get("strategy_space") == cmp.SPACE, "unrecognized native strategy space")
    proposal = c._native_optional_action(response)
    require(isinstance(proposal, dict), "unrecognized native probe wire")
    proposal = c._optional_proposal(proposal)
    available = {h: cmp.decode(card, h) for h, card in request["measured_policies"].items()}
    parent, candidate, reason = cmp.resolve(proposal, request, available)
    require(parent is not None and candidate is not None and reason == "valid", "invalid measured native edit")
    require(measured["policy_hash"] == H(candidate.settings()), "native probe candidate mismatch")
    if measured["status"] == "duplicate":
        return
    field = next(iter(proposal["changes"]))
    require(measured["parent_policy_hash"] == H(parent.settings())
            and measured["policy"] == candidate.settings()
            and measured["change"] == {"field": field, "from": parent.settings().get(field),
                                      "to": candidate.settings().get(field)}
            and measured["prediction"] == proposal["prediction"], "native probe measurement mismatch")


def _valid_development_dispatch(q, call, sent, native):
    if q["phase"] == "continuous_native_optional":
        return True
    if not native or q["phase"] != "continuous_commit" or q["probe_slot"] is not None or q.get("remaining_probe_attempts") != 0:
        return False
    turn = q["turn"]
    if "correction" not in q:
        return call == f"window:{turn}:choice" and len(q["probes"]) == 2
    from core.selection.continuous import _correction_request

    correction = q["correction"]
    original_call = correction["original_call_id"]
    return (call == f"window:{turn}:correction" and original_call in sent
            and q == _correction_request(sent[original_call][0], original_call, correction["validation_reason"]))


def metrics(scenarios):
    if scenarios is None:
        return None
    return {
        s: {
            "status": r["status"],
            "metrics": {
                k: r["metrics"][k]
                for k in ("total_return", "cagr", "max_drawdown", "closed_trade_count")
                if r.get("metrics") is not None and k in r["metrics"]
            },
        }
        for s, r in scenarios.items()
    }


def project(task, events, plan, report, parent, *, native=False):
    require(
        events and events[0][0] == "campaign_started" and events[-1][0] == "continuous_completed", "journal not closed"
    )
    done = events[-1][1]
    settled = [v for k, v in events if k == "continuous_settled"]
    require(
        done["status"] == "complete"
        and done["plan_sha256"] == plan["plan_sha256"]
        and len(settled) == len(plan["windows"])
        and H(settled) == done["settlement_sha256"],
        "settlement chain",
    )
    sent, returned, receipted = {}, {}, set()
    probes, calls, rows = [], [], []
    pending = commit = assay = last = None
    for kind, p in events:
        if kind == "dispatch_intent":
            q, call = p["request"], p["call_id"]
            s = q["settled_account"]
            require(
                last is not None
                and call not in sent
                and p["agent_hash"] == H(parent)
                and canonical(p["agent"]) == parent
                and H(q) == p["request_sha256"]
                and q["context_sha256"] == H({k: v for k, v in q.items() if k != "context_sha256"})
                and _valid_development_dispatch(q, call, sent, native)
                and {"evidence_id", "start", "end", "portfolio", "previous_prediction_outcome"} <= set(s)
                and all(k in last and last[k] == v for k, v in s.items()),
                "dispatch provenance",
            )
            sent[call] = (q, p["request_sha256"], H(last))
        elif kind == "worker_settled":
            call = p["call_id"]
            require(call in sent and call not in returned and sent[call][2] == H(last), "unbound worker settlement")
            returned[call] = p["result"]
        elif kind == "continuous_worker_receipt":
            call = p["call_id"]
            require(
                call in returned and call not in receipted and H(returned[call]) == p["result_sha256"], "worker receipt"
            )
            require(sent[call][2] == H(last), "worker window mismatch")
            receipted.add(call)
            q, pin, _ = sent[call]
            r = returned[call]
            resp = r.get("response") or {}
            decision = resp.get("decision")
            action = decision.get("action") if isinstance(decision, dict) else resp.get("action")
            entry = {
                "call_id": call,
                "request_sha256": pin,
                "worker_receipt_sha256": p["result_sha256"],
                "probe_slot": q["probe_slot"],
                "remaining_probe_attempts": q["remaining_probe_attempts"],
                "allowed_parent_policy_hashes": q["allowed_parent_policy_hashes"],
                "action": action,
                "worker_status": r["status"],
            }
            calls.append(entry)
            if action == "PROBE":
                require(pending is None and commit is None, "unsettled probe")
                pending = {**entry, "requested_decision": decision, "forecast": resp.get("prediction")}
                pending_binding = (q, resp)
        elif kind == "continuous_probe":
            require(pending is not None and commit is None, "orphan probe")
            bind_probe_receipt(*pending_binding, p, native=native)
            projection = {
                k: p[k]
                for k in (
                    "change",
                    "eligible",
                    "evidence_id",
                    "hypothesis_outcome",
                    "parent_policy_hash",
                    "policy",
                    "policy_hash",
                    "reason",
                    "status",
                )
                if k in p
            }
            projection["metrics"] = metrics(p.get("metrics"))
            probes.append({"request": pending, "measured_result": projection, "result_sha256": H(p)})
            pending = None
            pending_binding = None
        elif kind == "continuous_committed":
            call = p["call_id"]
            require(
                commit is None
                and pending is None
                and call in receipted
                and sent[call][2] == H(last)
                and p["after_settlement_sha256"] == H(last),
                "commitment provenance",
            )
            commit = {
                k: p[k]
                for k in (
                    "activation",
                    "after_settlement_sha256",
                    "as_of",
                    "call_id",
                    "choice",
                    "disposition",
                    "evidence_id",
                    "policy",
                )
            }
        elif kind == "composable_assessor_receipt":
            require(assay is None and p["decision_sha256"] == (H(commit) if commit else None), "assessor provenance")
            assay = p
        elif kind == "continuous_settled":
            if last:
                require(
                    assay
                    and pending is None
                    and set(assay["outcomes"]) == {"candidate", "continue", "entry_toggle"}
                    and all(assay[k] == p[k] for k in ("start", "end", "input_prefix_sha256"))
                    and assay["outcomes"]["candidate"]["metrics"] == p["portfolio"],
                    "outcome provenance",
                )
                projection = {
                    k: assay[k]
                    for k in (
                        "candidate_entries_enabled",
                        "incumbent_entries_enabled",
                        "candidate_policy_hash",
                        "incumbent_policy_hash",
                    )
                }
                projection.update(
                    receipt_sha256=H(assay), outcomes={k: metrics(v["metrics"]) for k, v in assay["outcomes"].items()}
                )
                rows.append(
                    {
                        "evidence_id": f"{task}:settled:{len(rows) + 1}:{H(p)}",
                        "prior_settlement_sha256": H(last),
                        "settlement_sha256": H(p),
                        "start": p["start"],
                        "end": p["end"],
                        "research_calls": calls,
                        "probes": probes,
                        "decision": commit,
                        "assessment": projection,
                        "forecast_outcome": p["previous_prediction_outcome"],
                    }
                )
            last, commit, assay = p, None, None
            calls, probes = [], []
    require(
        set(sent) == set(returned) == receipted
        and not calls
        and len(sent) == done["metering"]["settled_dispatches"]
        and len(rows) == len(settled) - 1
        and report["coverage"] == done["decision_coverage"],
        "incomplete stage",
    )
    return rows


def case_atoms(memory):
    atoms = set()

    def visit(v):
        if isinstance(v, dict):
            for x in v.values():
                visit(x)
        elif isinstance(v, list):
            for x in v:
                visit(x)
        elif isinstance(v, float) and len(str(v).split(".")[-1]) >= 5:
            atoms.add(str(v))
        elif isinstance(v, str):
            atoms.update(re.findall(r"\b\d{4}-\d{2}-\d{2}\b|\b[0-9a-f]{32,64}\b", v))
            if re.fullmatch(r"(?:D[12]:settled:|window:)\S+", v):
                atoms.add(v)

    visit(memory)
    return atoms


def assess(packet, response, review=None, seen=frozenset()):
    # A reviewed candidate is still analysis-only; no accepted-author or dispatch artifact is produced.
    scope = {"packet_sha256": H(packet), "parent_sha256": packet["parent_sha256"]}
    ret = {**scope, "retained": scope["parent_sha256"], "candidate": None}

    def stop(code):
        return {**ret, "disposition": code}

    if not isinstance(response, dict) or set(response) != KEYS:
        return stop("legacy_format" if isinstance(response, dict) and set(response) == OLD else "invalid_shape")
    if any(response[k] != v for k, v in scope.items()):
        return stop("stale_or_wrong_scope")
    ids = response["evidence_ids"]
    allowed = {r["evidence_id"] for r in packet["development_memory"]}
    if (
        not isinstance(ids, list)
        or any(not isinstance(x, str) or x not in allowed for x in ids)
        or len(ids) > len(allowed)
        or len(ids) != len(set(ids))
    ):
        return stop("unbound_evidence")
    rationale = response["rationale"]
    effect = response["expected_observable_difference"]
    edits = response["edits"]
    if (
        not isinstance(rationale, str)
        or not rationale.strip()
        or len(rationale) > 1800
        or not isinstance(effect, str)
        or len(effect) > 1000
    ):
        return stop("invalid_audit")
    if response["outcome"] == "NO_CHANGE":
        return stop("no_change" if edits == [] and not effect else "invalid_no_change")
    if (
        response["outcome"] != "PROPOSE"
        or not ids
        or not effect.strip()
        or not isinstance(edits, list)
        or not 1 <= len(edits) <= 2
    ):
        return stop("invalid_proposal")
    old = packet["method"]
    method = dict(old)
    fields = set()
    for e in edits:
        if not isinstance(e, dict) or set(e) != {"field", "before", "after"}:
            return stop("invalid_edit")
        f, b, a = e["field"], e["before"], e["after"]
        if (
            not isinstance(f, str)
            or f not in METHOD
            or f in fields
            or not isinstance(b, str)
            or not isinstance(a, str)
            or b == a
        ):
            return stop("invalid_edit")
        fields.add(f)
        s = old[f]
        i = s.find(b)
        if (b and (i < 0 or s.find(b, i + 1) >= 0)) or (not b and s):
            return stop("invalid_edit")
        method[f] = s[:i] + a + s[i + len(b) :]
    if not method["instruction"].strip() or len("".join(method.values()).encode()) > 6000:
        return stop("invalid_edit")
    h = H(method)
    if old == method or h in seen:
        return stop("duplicate_method")
    terms = case_atoms(packet["development_memory"])
    if any(
        Counter({t: method[f].count(t) for t in terms}) - Counter({t: old[f].count(t) for t in terms}) for f in METHOD
    ):
        return stop("copied_case_memory")
    bound = {**scope, "proposal_sha256": H(response), "method_sha256": h}
    if review is None:
        return {**stop("semantic_review_required"), "review_target": bound}
    if (
        not isinstance(review, dict)
        or set(review) != {*bound, "verdict", "reason"}
        or any(review[k] != v for k, v in bound.items())
    ):
        return stop("review_mismatch")
    if (
        review["verdict"] == "reject"
        and isinstance(review["reason"], str)
        and review["reason"]
        in ("task_memorization", "fixed_trading_action", "protocol_change", "foreign_evidence", "ambiguous")
    ):
        return stop("semantic_" + review["reason"])
    if review["verdict"] != "method_only" or review["reason"] is not None:
        return stop("invalid_review")
    return {
        **ret,
        "disposition": "method_candidate_offline",
        "candidate": method,
        "candidate_sha256": h,
        "review_target": bound,
    }


def author_response_schema(packet, *, packet_sha256=None):
    """Request strict output without authorizing or building any model dispatch."""
    evidence = [row["evidence_id"] for row in packet["development_memory"]]
    edits = {
        "type": "object",
        "additionalProperties": False,
        "required": ["field", "before", "after"],
        "properties": {
            "field": {"type": "string", "enum": list(METHOD)},
            "before": {"type": "string"},
            "after": {"type": "string"},
        },
    }
    return {
        "type": "object",
        "additionalProperties": False,
        "required": sorted(KEYS),
        "properties": {
            "outcome": {"type": "string", "enum": ["NO_CHANGE", "PROPOSE"]},
            "packet_sha256": {"type": "string", "enum": [H(packet) if packet_sha256 is None else packet_sha256]},
            "parent_sha256": {"type": "string", "enum": [packet["parent_sha256"]]},
            "edits": {"type": "array", "maxItems": 2, "items": edits},
            "evidence_ids": {
                "type": "array",
                "maxItems": len(evidence),
                "uniqueItems": True,
                "items": {"type": "string", "enum": evidence} if evidence else False,
            },
            "rationale": {"type": "string", "maxLength": 1800},
            "expected_observable_difference": {"type": "string", "maxLength": 1000},
        },
    }
