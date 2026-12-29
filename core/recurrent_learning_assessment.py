"""Read-only evaluator-only report over the actual closed recurrent path."""
from decimal import Decimal
from fractions import Fraction
from core.price_volume_agents import content_hash as H, file_hash
from core.researcher_method_contract import project, read_journal, require
from core import recurrent_neutral_evaluation as neutral
from core import recurrent_decision_voi as voi

SCENARIOS=('base','stress')
METRICS=('total_return','cagr','max_drawdown','closed_trade_count')

def _values(row):
    return {k:row['metrics'][k] for k in METRICS}|{'buy_fills':row['diagnostics']['buy_fills']}

def _local(plan,raw,decision,comparator):
    role='continue' if comparator=='CONTINUE' else 'entry_toggle'
    candidate=dict(policy_sha256=raw['candidate_policy_hash'],entries_enabled=raw['candidate_entries_enabled'])
    reference=(dict(policy_sha256=raw['incumbent_policy_hash'],entries_enabled=raw['incumbent_entries_enabled']) if role=='continue' else dict(policy_sha256=candidate['policy_sha256'],entries_enabled=not candidate['entries_enabled']))
    scope=dict(start=raw['start'],end=raw['end'],as_of=decision['as_of'],data_sha256=raw['input_prefix_sha256'],opening_account_sha256=H(raw['opening_account_sha256']),pending_orders_sha256=H(raw['opening_pending_sha256']),cost_sha256=H(plan['cost_scenarios']),revision_sha256=H(plan['files']),action_space_sha256=H([plan['grammar'],plan['strategy_space']]),budget_sha256=H(plan['approval']))
    method=plan['researcher_sha256']; evidence={i:decision['as_of'] for i in decision['choice']['evidence_ids']}
    # Date field is verified available-by cutoff, not an invented original measurement date.
    def rows(which,binding):
        return {s:dict(scope=scope,scenario=s,comparator=comparator,status=raw['outcomes'][which]['metrics'][s]['status'],receipt_id=H([H(raw),which,s]),binding=binding,method_sha256=method,disposition='MODEL_COMMITMENT' if which=='candidate' else 'CONTROL',decision_evidence=evidence if which=='candidate' else {},decision_sha256=H(decision) if which=='candidate' else None,metrics=_values(raw['outcomes'][which]['metrics'][s])) for s in SCENARIOS}
    a,b=rows('candidate',candidate),rows(role,reference)
    digests={k:{s:neutral.digest(v[s]) for s in SCENARIOS} for k,v in (('candidate',a),('reference',b))}
    result=neutral.compare(scope=scope,comparator=comparator,candidate=a,reference=b,expected_digests=digests,expected_bindings={'candidate':candidate,'reference':reference},expected_methods={'candidate':method,'reference':method})
    require(result['comparable'],'conditional neutral assessment failed')
    return dict(scope=scope,receipts_sha256=digests,comparison=result,assessor_receipt_sha256=H(raw),interpretation='conditional hindsight contrast, not decision advice or forecast grade')

def path_assessment(plan,report,journal_blob,parent_bytes):
    import hashlib
    require(hashlib.sha256(journal_blob).hexdigest()==report['journal'],'journal digest')
    require(H({k:v for k,v in plan.items() if k!='plan_sha256'})==report['plan']==plan['plan_sha256'],'plan binding')
    events=read_journal(journal_blob)
    projections=project(report['task'],events,plan,report,parent_bytes,native=True)
    receipts=[p for k,p in events if k=='composable_assessor_receipt']; require(len(receipts)==len(projections) and H(receipts)==report['tape'],'assessor tape digest')
    intents={p['call_id']:p for k,p in events if k=='dispatch_intent'}
    returned={p['call_id']:p['result'] for k,p in events if k=='worker_settled'}
    require(set(intents)==set(returned),'missing settled response')
    rejections={p['call_id']:p for k,p in events if k=='continuous_rejected_commitment'}
    seen=[]; rows=[]
    for raw,row in zip(receipts,projections,strict=True):
        require(H(raw)==row['assessment']['receipt_sha256'],'assessor binding')
        decisions=row['decision']; probes=[]; calls=[]
        probe_status={p['request']['call_id']:p['measured_result']['status'] for p in row['probes']}
        for call in row['research_calls']:
            cid=call['call_id']; q=intents[cid]['request']; r=returned[cid]
            value=r.get('response'); response=value if isinstance(value,dict) else {}
            ids=response.get('evidence_ids'); prior=q.get('sequential_feedback'); pred=response.get('prediction')
            grounded=isinstance(ids,list) and bool(ids) and all(isinstance(i,str) for i in ids) and len(ids)==len(set(ids)) and set(ids)<=set(q['evidence_ids'])
            prior_shape=prior is None or (isinstance(prior,dict) and isinstance(prior.get('hypothesis_outcome'),dict) and 'verdict' in prior['hypothesis_outcome'] and isinstance(prior.get('evidence_id'),str))
            prior_ok=(isinstance(pred,dict) and 'prior_verdict' in pred and prior_shape and pred['prior_verdict']==(prior['hypothesis_outcome']['verdict'] if prior is not None else None) and (prior is None or grounded and prior['evidence_id'] in ids))
            disposition=('rejected_commitment' if cid in rejections else 'probe_'+probe_status[cid] if cid in probe_status else 'valid_commitment' if decisions is not None and decisions['call_id']==cid else 'unclassified')
            calls.append(dict(call_id=cid,request_sha256=H(q),response_sha256=H(r),action=call['action'],response_disposition=disposition,malformed_prediction=not isinstance(pred,dict),rejection_reason=rejections[cid]['reason'] if cid in rejections else None,grounded_citations=bool(grounded and prior_ok),cited_ids=ids if grounded else None,available_ids=q['evidence_ids'],probe_slots=q['remaining_probe_attempts'],usage=r['usage'],cost_usd=r['provider_cost_usd']))
        for p in row['probes']:
            v=p['measured_result']; f=p['request']['forecast']; key=[row['prior_settlement_sha256'],v.get('parent_policy_hash'),v.get('policy_hash')]
            novel=v['status']=='measured' and key not in seen
            if v['status']=='measured': seen.append(key)
            probes.append(dict(call_id=p['request']['call_id'],receipt_sha256=p['result_sha256'],status=v['status'],eligible=v.get('eligible'),distinct_same_state_contrast=novel,forecast={k:f.get(k) for k in ('metric','direction','minimum_effect','prior_verdict')} if isinstance(f,dict) else None,outcome=v.get('hypothesis_outcome'),change=v.get('change')))
        validity='valid_commitment' if decisions else 'no_valid_commitment'
        effects=None; unchanged=None; action=None
        if decisions is not None:
            dcall=next(x for x in calls if x['call_id']==decisions['call_id']); require(dcall['grounded_citations'],'committed evidence not grounded')
            action=decisions['choice']['action']; unchanged=raw['candidate_entries_enabled']==raw['incumbent_entries_enabled'] and raw['candidate_policy_hash']==raw['incumbent_policy_hash']
            effects={label:_local(plan,raw,decisions,label) for label in ('CONTINUE','ENTRY_TOGGLE')}
        rows.append(dict(window=raw['window'],validity=validity,action=action,unchanged=unchanged,decision_sha256=H(decisions) if decisions else None,prior_settlement_sha256=row['prior_settlement_sha256'],settlement_sha256=row['settlement_sha256'],assessor_receipt_sha256=H(raw),forecast_outcome=row['forecast_outcome'],counterfactuals=effects,research_calls=calls,probes=probes,decision_value=dict(expected_information_gain=None,terminal_regret=None,reason='no predeclared latent target, utility or complete alternative oracle for this market trace')))
    total=sum((Decimal(v['provider_cost_usd']) for v in returned.values()),Decimal(0))
    return dict(schema='recurrent-learning-assessment/v1',task=report['task'],role=report['role'],researcher_sha256=report['parent'],world=report['world'],opening=report['opening'],source_plan_sha256=report['plan'],source_report_sha256=H(report),source_journal_sha256=report['journal'],source_result_sha256=report['result'],assessor_tape_sha256=report['tape'],windows=rows,resources=dict(calls=len(returned),cost_usd=str(total),input_tokens=sum(v['usage']['input_tokens'] for v in returned.values()),output_tokens=sum(v['usage']['output_tokens'] for v in returned.values())),trading_outcome=report['metrics'],original_gate_rows=report['rows'],qualification=False)

def pair_assessment(a,b,left,right,gate):
    require(a['task']==b['task'] and a['world']==b['world'] and a['opening']==b['opening'],'unmatched pair')
    for report,side in ((a,left),(b,right)):
        require(side['source_report_sha256']==H(report) and side['source_journal_sha256']==report['journal'] and side['researcher_sha256']==report['parent'],'wrong path assessment')
    return dict(schema='recurrent-learning-pair-assessment/v1',task=a['task'],parent_assessment_sha256=H(left),challenger_assessment_sha256=H(right),source_reports_sha256=[H(a),H(b)],original_gate=gate,trading_delta={s:{k:b['metrics'][s][k]-a['metrics'][s][k] for k in METRICS} for s in SCENARIOS},resources={'parent':left['resources'],'challenger':right['resources']},decision_value=None,reason='market trace has no complete decision oracle; see each path for conditional comparisons and probe outcomes',qualification=False)

def known_decision_assessment(case,key,pin,responses):
    # Only separately pre-registered evaluator-owned known-answer tasks use this API.
    # No case/key/optimal value reaches any model in recurrent market runner.
    iterator=iter(responses)
    result=voi.play(case,key,pin,lambda _:next(iterator,None))
    require(next(iterator,None) is None,'extra unused responses')
    def rational(x):
        if isinstance(x,Fraction):return str(x)
        if isinstance(x,dict):return {k:rational(v) for k,v in x.items()}
        if isinstance(x,(list,tuple)):return [rational(v) for v in x]
        return x
    return dict(schema='known-decision-assessment/v1',oracle_seal=pin,evaluator_source_sha256=file_hash(voi.__file__),response_trace_sha256=H(responses),result=rational(result),qualification=False)
