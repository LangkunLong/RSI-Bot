"""Offline candidate: causal typed evidence projection; no action/eligibility changes."""
import hashlib
import json
import math
import re

SCHEMA = "typed-evidence-provenance/v3"
LANES = ("base", "stress")
PATTERN = re.compile(r"window:(\d+):(settled|committed|probe:[12])$")
METRICS = {"cagr":"cagr", "max_drawdown":"max_drawdown", "closed_trades":"closed_trade_count"}

def canonical(value):
    return (json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n").encode()

def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()

def check(ok, message):
    if not ok:
        raise ValueError("evidence provenance: " + message)

def context(request):
    fields = {k:v for k,v in request.items() if k != "context_sha256"}
    return {**fields, "context_sha256":digest(fields)}

def identify(key):
    m = PATTERN.fullmatch(key)
    check(m is not None, "unrecognized historical evidence ID")
    return int(m.group(1)), m.group(2)

def checked_lanes(rows):
    check(set(rows) == set(LANES), "cost lane mismatch")
    for lane in LANES:
        row = rows[lane]
        if row["status"] == "incomplete":
            check(row == {"status":"incomplete", "metrics":None}, "malformed incomplete measurement row")
            continue
        check(row["status"] == "complete", "unknown measured lane status")
        for key in METRICS.values():
            value = row["metrics"][key]
            check((key == "cagr" and value is None) or (type(value) in (int,float) and math.isfinite(value)), "nonfinite measured metric")
    return rows

# Exactly the fields of the native continuous _window_metrics receipt. Preserve
# every numeric and diagnostic value (including nested counts) losslessly.
ROW_FIELDS = ("status", "metrics", "diagnostics")
METRIC_FIELDS = ("cagr", "max_drawdown", "total_return", "initial_equity", "final_equity", "closed_trade_count")
DIAGNOSTIC_FIELDS = ("buy_fills", "sell_fills", "exit_counts", "skipped_entry_counts",
    "mean_close_exposure", "end_cash_usd", "end_open_positions",
    "turnover_over_window_open_equity", "friction_usd", "prior_close_spy_regime_sessions",
    "last_evaluated_signal_close_spy_regime")
METRIC_UNITS = {"cagr":"fraction", "max_drawdown":"fraction", "total_return":"fraction",
                "initial_equity":"USD", "final_equity":"USD", "closed_trade_count":"count"}


def measurement_vector(row):
    if row["status"] == "incomplete":
        check(row == {"status":"incomplete", "metrics":None}, "malformed incomplete measurement row")
        return ["incomplete", None, None]
    check(row["status"] == "complete" and set(row) == set(ROW_FIELDS) and set(row["metrics"]) == set(METRIC_FIELDS)
          and set(row["diagnostics"]) == set(DIAGNOSTIC_FIELDS), "unknown measurement row shape")
    return [row["status"], [row["metrics"][k] for k in METRIC_FIELDS],
            [row["diagnostics"][k] for k in DIAGNOSTIC_FIELDS]]


def core_settlement(row):
    return {k:v for k,v in row.items() if k not in ("account_sha256","p0_sha256","input_prefix_sha256")}

def same_prediction(projected, original, truncated=False):
    if not truncated:
        return projected == original
    return ({k:v for k,v in projected.items() if k != "rationale"} ==
            {k:v for k,v in original.items() if k != "rationale"}
            and original["rationale"].startswith(projected["rationale"]))

def same_probe(visible, actual):
    return ({k:v for k,v in visible.items() if k not in ("prediction","rationale_truncated")} ==
            {k:v for k,v in actual.items() if k != "prediction"}
            and ("prediction" not in actual or same_prediction(visible["prediction"],actual["prediction"],visible.get("rationale_truncated",False))))

def project(request, agent, prefix, expected_plan_sha):
    """prefix is already verified causal journal events, never a complete future tape."""
    check(context(request) == request and "evidence_provenance" not in request, "noncanonical original request")
    check(prefix and prefix[0]["event_type"] == "campaign_started", "missing trajectory identity")
    check(all(e["sequence"] == i for i,e in enumerate(prefix,1)), "noncontiguous causal prefix")
    identity = prefix[0]["payload"]["identity"]
    check(identity["plan_sha256"] == expected_plan_sha and
          digest({k:v for k,v in identity.items() if k not in ("plan_sha256","paid_journal_id")}) == expected_plan_sha, "wrong trajectory")
    costs = identity["cost_scenarios"]
    check([p["scenario_id"] for p in costs] == list(LANES), "cost lane identity")
    index, calls = {}, {}
    for event in prefix[1:]:
        t,p,s = event["event_type"],event["payload"],event["sequence"]
        if t in ("continuous_probe","continuous_settled","continuous_committed"):
            key = p["evidence_id"]
            check(key not in index, "duplicate evidence ID")
            index[key] = (s,p,t)
        if t == "dispatch_intent":
            check(p["call_id"] not in calls, "duplicate dispatch ID")
            calls[p["call_id"]] = (s,p)
    turn = request["turn"]
    current_id = request["settled_account"]["evidence_id"]
    check(current_id == f"window:{turn}:settled", "wrong current window")
    current_seq,current,t = index[current_id]
    check(t == "continuous_settled" and core_settlement(current) == request["settled_account"], "current settlement differs")
    # No future receipt or request may enter this causal projection.
    check(all(identify(k)[0] <= turn for k in index), "future receipt supplied")
    first = index["window:0:settled"][1]
    trajectory = digest({"plan_sha256":expected_plan_sha,"first_visible_settlement_sha256":digest(first)})
    receipts = {}
    assertions = []
    measurement_rows, measurement_index = [], {}

    def compact_rows(rows):
        checked_lanes(rows)
        refs = {}
        for lane in LANES:
            vector = measurement_vector(rows[lane])
            key = canonical(vector)
            if key not in measurement_index:
                measurement_index[key] = len(measurement_rows)
                measurement_rows.append(vector)
            refs[lane] = measurement_index[key]
        return refs

    def compact_settlement(row):
        # The nonmeasurement keys and matched entry feedback remain verbatim.
        original = core_settlement(row)
        return {**original, "portfolio": compact_rows(original["portfolio"]),
                "fixed_p0": compact_rows(original["fixed_p0"])}
    def historical(key, upper):
        check(key in index, "missing cited evidence")
        s,row,kind = index[key]
        window,_ = identify(key)
        check(s < upper and window < turn, "late or nonhistorical receipt")
        return s,row,kind,window
    def add(key, item):
        if key in receipts:
            check(receipts[key] == item, "conflicting receipt projection")
        receipts[key] = item
    def base_item(key,s,row,window):
        return {"trajectory_sha256":trajectory, "window":window,"evidence_id":key,
                "receipt_sha256":digest(row), "event_sequence":s,
                "availability":"recorded_same_run", "role":"historical_reasoning_only"}
    for prior in request["prior_decisions"]:
        cid=prior["evidence_id"]
        cs,commit,kind,w=historical(cid,current_seq)
        check(kind == "continuous_committed" and prior["as_of"] == commit["as_of"], "prior commitment/window mismatch")
        choice=commit["choice"]
        check(commit.get("disposition") in ("first_pass","corrected") and
              prior["decision_evidence_ids"] == choice["evidence_ids"] and prior["action"] == choice["action"] and
              prior["policy"] == commit["policy"] and same_prediction(prior["prediction"],choice["prediction"],prior.get("rationale_truncated",False)),
              "prior assertion differs from accepted commitment")
        ds,intent=calls[commit["call_id"]]
        old=intent["request"]
        check(ds < cs and digest(old) == intent["request_sha256"] and
              context(old) == old and choice["context_sha256"] == old["context_sha256"] and
              old["turn"] == w and intent["agent"] == agent and intent["agent_hash"] == digest(agent),
              "original accepted request identity mismatch")
        sid=f"window:{w}:settled"
        ss,settled,sk,_=historical(sid,ds)
        check(sk=="continuous_settled" and commit["after_settlement_sha256"] == digest(settled) and
              old["settled_account"] == core_settlement(settled) and settled["end"] == commit["as_of"], "prior settlement identity mismatch")
        # A retained rationale can discuss an observed probe without formally citing it.
        # Preserve that bounded original request's visible settlement and all probes,
        # including failed/duplicate tests, separately from the model's original citations.
        original_probe_ids = [p["evidence_id"] for p in old["probes"]]
        observed_probe_ids = [key for key,(seq,_,typ) in index.items()
                              if typ == "continuous_probe" and identify(key)[0] == w and ss < seq < ds]
        check(original_probe_ids == observed_probe_ids, "prior visible probes differ from causal request history")
        visible_ids = [sid,*original_probe_ids]
        assertions.append({"prior_decision_evidence_id":cid,"rationale_source":"model_assertion_not_audited_measurement",
                           "original_request_sha256":intent["request_sha256"],"decision_evidence_ids":choice["evidence_ids"],
                           "original_visible_receipt_ids":visible_ids})
        for key in dict.fromkeys([*choice["evidence_ids"],*visible_ids]):
            check(key in old["evidence_ids"],"historical ID absent from original allowed receipt list")
            s,row,typ,j=historical(key,ds)
            item=base_item(key,s,row,j)
            if typ == "continuous_settled":
                check(identify(key)[1]=="settled", "settlement ID mismatch")
                checked_lanes(row["portfolio"]);checked_lanes(row["fixed_p0"])
                item.update({"kind":"settlement","window_start":row["start"],"window_end":row["end"],
                             "visible_input_prefix_sha256":row["input_prefix_sha256"],"record":compact_settlement(row)})
            elif typ == "continuous_probe":
                check(j==w and s>ss, "probe window/sequence mismatch")
                visible=[p for p in old["probes"] if p["evidence_id"]==key]
                check(len(visible)==1 and same_probe(visible[0],row),"probe differs from original accepted request")
                item["kind"]="probe"
                if row["status"]!="measured":
                    item.update({"availability":"not_measured","status":row["status"],"reason":row["reason"]})
                    if "policy_hash" in row:
                        item["policy_hash"] = row["policy_hash"]
                else:
                    ph=row["parent_policy_hash"];ch=row["policy_hash"]
                    check(ph in old["measured_policies"] and ch in old["measured_policies"] and
                          old["measured_policies"][ch]==row["policy"] and digest(row["policy"])==ch and
                          digest(old["measured_policies"][ph])==ph, "candidate/parent policy identity mismatch")
                    metrics=checked_lanes(row["metrics"])
                    pp=[(ps,p) for ps,p,pt in index.values() if pt=="continuous_probe" and
                        identify(p["evidence_id"])[0]==w and ps<s and p.get("status")=="measured" and p.get("policy_hash")==ph]
                    if ph == old["incumbent_policy_hash"] and old["incumbent_entries_enabled"]:
                        parent=checked_lanes(settled["portfolio"]);parent_source=sid
                    elif pp:
                        check(len(pp)==1, "ambiguous measured parent")
                        ps,pr=pp[0];parent=checked_lanes(pr["metrics"]);parent_source=pr["evidence_id"]
                        vis=[p for p in old["probes"] if p["evidence_id"]==parent_source]
                        check(len(vis)==1 and same_probe(vis[0],pr), "parent probe receipt mismatch")
                    else:
                        parent=None;parent_source=None
                    pred=row["prediction"];metric=pred["metric"];direction=pred["direction"];field=METRICS[metric]
                    check(direction in ("increase","decrease"), "unknown forecast direction")
                    # A disabled incumbent's actual probe parent is the matched
                    # entries-on sidecar. Only these two metric values are
                    # explicitly present in that historical receipt.
                    matched = None
                    matched_field = None
                    selected_field = {"max_drawdown":"max_window_drawdown", "closed_trades":"closed_trades"}.get(metric)
                    if parent is None and ph == old["incumbent_policy_hash"] and not old["incumbent_entries_enabled"]:
                        entry_feedback = settled.get("matched_entry_feedback")
                        if entry_feedback is not None and selected_field is not None:
                            check(entry_feedback["policy_hash"] == ph
                                  and entry_feedback["factual_entries_enabled"] is False
                                  and set(entry_feedback["entries_on"]) == set(LANES),
                                  "matched parent sidecar identity mismatch")
                            matched = {lane: entry_feedback["entries_on"][lane][selected_field] for lane in LANES}
                            check(all(type(v) in (int, float) and math.isfinite(v) for v in matched.values()),
                                  "invalid matched parent metric")
                            parent_source = sid
                            matched_field = "matched_entry_feedback.entries_on." + selected_field
                    signed=row["hypothesis_outcome"]["signed_effects"]
                    check(set(signed)==set(LANES) or (signed == {} and row["hypothesis_outcome"]["verdict"] == "inconclusive"), "signed-effect lane mismatch")
                    # Native measured probes may contain incomplete lanes.
                    known_incomplete = any(metrics[lane]["status"] == "incomplete" for lane in LANES)
                    if parent is not None:
                        known_incomplete = known_incomplete or any(parent[lane]["status"] == "incomplete" for lane in LANES)
                    check(not known_incomplete or (signed == {} and row["hypothesis_outcome"]["verdict"] == "inconclusive"),
                          "incomplete measured operands cannot have a graded forecast")
                    comparisons={}
                    for lane in LANES:
                        cv=None if metrics[lane]["metrics"] is None else metrics[lane]["metrics"][field]
                        pv=(matched[lane] if matched is not None else
                            None if parent is None or parent[lane]["metrics"] is None else parent[lane]["metrics"][field])
                        sv=signed.get(lane)
                        check(not signed or (type(sv) in (int,float) and math.isfinite(sv)),
                              "invalid signed effect")
                        raw=None if pv is None or cv is None else cv-pv
                        if raw is not None and sv is not None:
                            check(math.isclose(sv,raw if direction=="increase" else -raw,rel_tol=1e-12,abs_tol=1e-12), "signed effect not equal to recorded operands")
                        comparisons[lane]={"candidate_value":cv,"parent_value":pv,
                                           "actual_candidate_minus_parent":raw,
                                           "forecast_direction_signed_effect":sv}
                    available_parents = sum(value["parent_value"] is not None for value in comparisons.values())
                    parent_availability = ("recorded" if available_parents == len(LANES) else
                         "partially_recorded" if available_parents else "unavailable_in_recorded_receipts")
                    item.update({"window_start":settled["start"],"window_end":settled["end"],
                                 "visible_input_prefix_sha256":settled["input_prefix_sha256"],
                                 "candidate_policy_hash":ch,"candidate_policy":row["policy"],
                                 "parent_policy_hash":ph,"parent_policy":old["measured_policies"][ph],
                                 "parent_operand_source":parent_source,
                                 "parent_operand_field":matched_field,
                                 "parent_operand_availability":parent_availability,
                                 "scope":"retrospective_entries_enabled_sidecars",
                                 "eligible_vs_fixed_p0":row["eligible"],"eligibility_reason":row["reason"],
                                 "forecast_metric":metric,"forecast_direction":direction,"forecast_minimum_effect":pred["minimum_effect"],
                                 "forecast_verdict":row["hypothesis_outcome"]["verdict"], "forecast_effect_availability":"recorded" if signed else "unavailable_in_recorded_receipts","comparisons_by_cost":comparisons,
                                 "candidate_measured_rows":compact_rows(metrics)})
            elif typ == "continuous_committed":
                item.update({"kind":"commitment","rationale_source":"model_assertion_not_audited_measurement",
                             "action":row["choice"]["action"],"policy":row["policy"]})
            else:
                raise ValueError("evidence provenance: unsupported receipt kind")
            add(key,item)
    supplement={"schema":SCHEMA,"trajectory_sha256":trajectory,"cost_scenarios":costs,
                "field_provenance":{"prior_decisions.prediction.rationale":"model_assertion_not_audited_measurement",
                  "probes.hypothesis_outcome.signed_effects":"forecast_direction_adjusted_candidate_minus_cited_parent",
                  "probes.eligible":"risk_and_activity_eligibility_vs_fixed_p0_not_forecast_verdict",
                  "settled_account.portfolio":"factual_deployed_portfolio",
                  "settled_account.fixed_p0":"fixed_p0_control",
                  "settled_account.matched_entry_feedback.entries_on":"same_policy_entry_enabled_sidecar",
                  "settled_account.matched_entry_feedback.entries_off":"same_policy_entry_disabled_sidecar",
                  "sequential_feedback.hypothesis_outcome.signed_effects":"forecast_direction_adjusted_changed_action_minus_continued_incumbent_or_probe_minus_cited_parent",
                  "agent.research_notes":"historical_development_context_not_this_run_measurement",
                  "agent.instruction":"research_method_context_not_this_run_measurement"},
                "metric_contract_precedence":"Current metric contract overrides incompatible legacy metric reporting demands. "
                    "An unavailable metric is not required or numerically inferable, including zero. "
                    "Fixed P0 is a separate comparison, available only as recorded.",
                "metric_availability":{"achieved_M1":{"status":"unavailable","reason":"not_defined_in_current_hypothesis_contract"}},
                "role":"historical_reasoning_only_not_additional_current_action_parents_or_citation_whitelist",
                "measurement_table":{
                  "row_reference":"Historical settlement portfolio/fixed_p0 and probe candidate_measured_rows map each cost lane to a zero-based index in rows. Complete rows contain status, ordered metrics and ordered diagnostics. Incomplete rows encode status=incomplete, metrics=null and absent diagnostics as [incomplete,null,null].",
                  "null_values":"A null measurement or forecast effect is unavailable; it is not zero.", "row_fields":list(ROW_FIELDS),"metric_fields":list(METRIC_FIELDS),
                  "metric_units":METRIC_UNITS,"diagnostic_fields":list(DIAGNOSTIC_FIELDS),
                  "rows":measurement_rows},
                "prior_assertions":assertions,"historical_receipts":list(receipts.values())}
    return context({**request,"evidence_provenance":supplement})
