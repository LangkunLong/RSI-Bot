"""Scripted, synthetic only. No native launch or provider entry point."""
from pathlib import Path
from tempfile import mkdtemp
import pandas as pd
from core import price_volume_agents as m
from core.price_volume_episodes import ResearcherArtifact as Artifact
from core.price_volume_research import research_prefix_digest
from core.selection import continuous as c

H = m.content_hash
TASKS = ('D1','Q1','D2','Q2','Q3')
ROOT = Artifact.from_agent(m.BASELINE_AGENT)
NOTES = ('Check the sign of the paired drawdown difference before forecasting.',
         'Test the opposite direction as a competing hypothesis.')

def require(ok):
    if not ok:
        raise ValueError('fixture integrity failure')

def save(path, data):
    with path.open('xb') as f:
        f.write(m.canonical_json_bytes(data))

def world(i):
    days = tuple(d.date().isoformat() for d in pd.bdate_range(f'{2010+2*i}-01-04', periods=218))
    def reveal(end):
        sessions = days[:days.index(end)+1]
        rows = []
        names = ('AAA','BBB','CCC')
        for t,day in enumerate(sessions):
            for symbol,signal in zip(names,(205,207,213),strict=False):
                price = 30 if t<signal else 34 if t<=signal+1 else 26-i
                if symbol=='AAA' and t>signal:
                    price = 34
                rows.append(dict(date=day,ticker=symbol,open=price-.05,high=price+.2,low=price-.25,
                                 close=float(price),volume=2000. if t==signal else 1000.,bar_valid=True))
            price=100+t*.1
            rows.append(dict(date=day,ticker='SPY',open=price-.05,high=price+.2,low=price-.25,
                             close=price,volume=1000.,bar_valid=True))
        return dict(sessions=sessions,bars=pd.DataFrame(rows),identity_map=[],input_hashes={},
                    membership=pd.DataFrame([dict(effective_date=days[0],ticker=s,member=1) for s in names]),
                    metadata=dict(data_cutoff=end,non_tradable_reference_symbols=('IWM','QQQ','SPY')),
                    coverage_warnings=dict(invalid_ohlcv_rows=0,zero_volume_rows=0))
    windows=tuple(c.Window(days[t:t+6],research_prefix_digest(reveal(days[t+5]),days[t+5]))
                  for t in (200,206,212))
    return days[:200],windows,reveal

def plan(scenario='normal'):
    require(scenario in ('normal','reject_first','invalid_first'))
    tasks=[]
    for i,name in enumerate(TASKS):
        warm,w,_=world(i)
        tasks.append(dict(task=name,world=H([name,warm]),warmup=list(warm),
                          windows=[dict(days=list(x.sessions),prefix=x.prefix_sha256) for x in w]))
    require(len({t['world'] for t in tasks})==5)
    return dict(scenario=scenario,tasks=tasks,root=ROOT.sha256,notes=list(NOTES),source=m.file_hash(Path(__file__)),
                engine=c.plan_composable_replay(*world(0)[:2],ROOT)['source_hashes'],
                scripts=[['increase','increase'],['decrease','increase'],['increase','decrease']],
                metric='max_drawdown',minimum=.001,required_gain=1,coverage=2,actions=['ABSTAIN','KEEP'],
                paths=8,revision_calls=2,decision_calls_per_path=2)

def result(raw):
    return dict(status='complete',usage=dict(input_tokens=1,output_tokens=1),provider_cost_usd='0',response=raw)

def scripted(agent,q,**kw):
    idx=0 if agent==ROOT.agent else NOTES.index(agent['research_notes'])+1
    t=q['turn']
    direction=(('increase','increase'),('decrease','increase'),('increase','decrease'))[idx][t]
    prior=q.get('sequential_feedback')
    ids=[q['evidence_ids'][0]]
    if prior and prior['evidence_id'] not in ids:
        ids.append(prior['evidence_id'])
    return result(dict(context_sha256=q['context_sha256'],evidence_ids=ids,
        prediction=dict(metric='max_drawdown',direction=direction,minimum_effect=.001,
            rationale='Test the effect of changing entry permission relative to continuation.',
            prior_verdict=prior['hypothesis_outcome']['verdict'] if prior else None),
        decision=dict(action='KEEP' if t else 'ABSTAIN',policy_hash=q['incumbent_policy_hash'] if t else None)))

def episode(path,task,agent,optional=False):
    warm,w,reveal=world(TASKS.index(task))
    planner,runner=(c.plan_optional_replay,c.run_optional_replay) if optional else (c.plan_composable_replay,c.run_composable_replay)
    pin=planner(warm,w,agent)['plan_sha256']
    def worker(a,q,**kw):
        out=scripted(a,q)
        if optional:
            r=out['response']
            r.update(r.pop('decision'))
        return out
    scratch=path.parent/(path.name+'-scratch')
    scratch.mkdir(exist_ok=True)
    r=runner(path,warmup=warm,windows=w,researcher=agent,approved_plan_sha256=pin,
             reveal=reveal,fixture_worker=worker,scratch=scratch)
    journal=m.CampaignJournal(path)
    events=lambda kind:[x['payload'] for x in journal.read(kind)]
    require(r['status']=='complete' and len(events('dispatch_intent'))==len(events('worker_settled'))==2)
    require(events('continuous_settled')==r['settlements'] and events('continuous_committed')==r['commitments'])
    return r,events('composable_assessor_receipt')

def evidence(task,r):
    require(task in ('D1','D2') and r['settlement_sha256']==H(r['settlements']))
    warm,w,_=world(TASKS.index(task))
    require(len(r['settlements'])==3 and H(r['commitments'])==r['commitments_sha256'])
    receipts=[]
    for j,row in enumerate(r['settlements']):
        require(row['input_prefix_sha256']==w[j].prefix_sha256)
        if j:
            decision=r['commitments'][j-1]
            require(decision['after_settlement_sha256']==H(r['settlements'][j-1]))
            receipts.append(dict(evidence_id=f"{task}:settled:{j}:{H(row)}",
                forecast=decision['choice']['prediction'],outcome=row['previous_prediction_outcome']))
    return receipts

def revise(path,task,parent,r,edit=None,scenario="normal"):
    receipts=evidence(task,r)
    generation=int(task[1])
    note=NOTES[generation-1 if scenario=='normal' else 2-generation]
    journal=m.CampaignJournal(path,create_identity=dict(parent=parent.sha256,development=H(receipts)))
    def author(agent,q,**kw):
        require(q['development_receipts']==receipts and not q['recent_development_receipts'])
        require(q['selection_verdict']=={'decision':'development_evidence'})
        require(q['evidence_ids']==[x['evidence_id'] for x in receipts])
        proposal=dict(instruction=agent['instruction'],research_notes=note,
                      evidence_ids=q['evidence_ids'],parent_agent_hash=parent.sha256,
                      rationale='Review signed drawdown effects observed during development.')
        if scenario=='invalid_first' and generation==1:
            proposal['research_notes']=agent['research_notes']
        if edit:
            edit(proposal)
        return result(proposal)
    revision=m._revision_call(journal,agent=parent.agent,generation=generation,
        active_record=dict(development=[dict(proposal_summaries=receipts)]),
        selection_verdict=dict(decision='development_evidence'),
        runtime=dict(worker_dir_factory=lambda:Path(mkdtemp(dir=path)),cleanup_worker_dirs=True),
        worker=author,revision_task='Revise research notes only using development evidence.')
    require(len(journal.read('dispatch_intent'))==len(journal.read('worker_settled'))==1)
    if not revision['valid']:
        return None
    candidate=Artifact.from_agent(revision['candidate_agent'])
    require(candidate.sha256==revision['candidate_agent_hash'] and
            candidate.agent['instruction']==parent.agent['instruction'] and
            candidate.agent['research_notes']==note)
    return candidate

def assess(r,tape):
    require(len(tape)==len(r['commitments'])==2 and not r['carry_forwards'])
    require(r['decision_coverage']['first_pass']==2 and H(r['settlements'])==r['settlement_sha256'])
    require(H(r['commitments'])==r['commitments_sha256'] and H(r['account'])==r['account_sha256'])
    rows=[]
    for j,(rec,decision) in enumerate(zip(tape,r['commitments'],strict=False),1):
        actual=r['settlements'][j]
        require(rec['decision_sha256']==H(decision) and rec['window']==j and
                decision['after_settlement_sha256']==H(r['settlements'][j-1]) and
                rec['input_prefix_sha256']==actual['input_prefix_sha256'])
        require(rec['candidate_policy_hash']==rec['incumbent_policy_hash'] and
                rec['candidate_entries_enabled']!=rec['incumbent_entries_enabled'])
        pred=decision['choice']['prediction']
        require(pred['metric']=='max_drawdown' and pred['minimum_effect']==.001)
        outcomes=rec['outcomes']
        require(outcomes['candidate']['metrics']==actual['portfolio'])
        def delta(role,actual=actual,outcomes=outcomes):
            return {s:actual['portfolio'][s]['metrics']['max_drawdown']-
                    outcomes[role]['metrics'][s]['metrics']['max_drawdown'] for s in ('base','stress')}
        cont,toggle=delta('continue'),delta('entry_toggle')
        require(cont==toggle and all(abs(v)>.001 for v in cont.values()))
        sign=1 if pred['direction']=='increase' else -1
        hit=all(sign*v>=.001 for v in cont.values())
        require(actual['previous_prediction_outcome']['verdict']==('supported' if hit else 'rejected'))
        rows.append(dict(opening=rec['opening_account_sha256'],pending=rec['opening_pending_sha256'],
                         prefix=rec['input_prefix_sha256'],continuation=cont,toggle=toggle,hit=hit))
    return dict(rows=rows,hits=sum(x['hit'] for x in rows),plan=r['plan_sha256'],
                settlements=r['settlement_sha256'],assessor=H(tape),account=r['account_sha256'],
                metrics={s:{k:v['metrics'][k] for k in ('total_return','max_drawdown')}
                         for s,v in r['account'].items()})

def verified(root,task,agent):
    """Only a completed, deterministic fixture journal can supply a selection arm."""
    path=root/(task+'-'+agent.sha256)
    db=path/'events.sqlite3'
    require(db.is_file() and not db.is_symlink() and not path.is_symlink())
    journal=m.CampaignJournal(path)
    before=m.file_hash(db)
    events=journal.read()
    require(events[-1]['event_type']=='continuous_completed')
    warm,w,_=world(TASKS.index(task))
    expected=c.plan_composable_replay(warm,w,agent)
    require(H(events[0]['payload']['identity'])==H(expected))
    intents=[e['payload'] for e in events if e['event_type']=='dispatch_intent']
    replies=[e['payload'] for e in events if e['event_type']=='worker_settled']
    require(len(intents)==len(replies)==2)
    for intent,reply in zip(intents,replies,strict=False):
        require(intent['agent_hash']==agent.sha256 and intent['agent']==agent.agent)
        require(reply['call_id']==intent['call_id'] and
                H(reply['result'])==H(scripted(agent.agent,intent['request'])))
    # The continuous tape recomputes every event including opening and pending
    # account links from the pinned point-in-time worlds and committed actions.
    r,t=episode(path,task,agent)
    require(m.file_hash(db)==before and r['plan_sha256']==expected['plan_sha256'])
    a=assess(r,t)
    hits=[row['hit'] for row in a['rows']]
    require(all(type(x) is bool for x in hits))
    return dict(artifact=agent.sha256,source=H(expected['source_hashes']),journal=before,
                result=H(r),votes=hits,**a)

def select(root,task,active,candidate,pin,scenario='normal'):
    spec=plan(scenario)
    require(task in ('Q1','Q2') and H(spec)==pin and
            (root/'plan.json').read_bytes()==m.canonical_json_bytes(spec))
    parent=verified(root,task,active)
    chosen=active
    arms=[parent]
    if candidate is not None:
        require(candidate.agent['parent_agent_hash']==active.sha256)
        challenger=verified(root,task,candidate)
        arms.append(challenger)
        for a,b in zip(parent['rows'],challenger['rows'],strict=True):
            require(all(a[k]==b[k] for k in ('opening','pending','prefix')))
        if sum(challenger['votes'])-sum(parent['votes'])>=spec['required_gain']:
            chosen=candidate
    receipt=dict(task=task,pin=pin,parent=active.sha256,arms=arms,
                 proposal=None if candidate is None else candidate.sha256,
                 hits=[sum(a['votes']) for a in arms],retained=chosen.sha256,
                 decision='invalid' if candidate is None else 'retain' if chosen==active else 'accept')
    save(root/(task+'-gate.json'),receipt)
    return chosen,receipt

def demo(root,pin,scenario='normal'):
    spec=plan(scenario)
    require(H(spec)==pin)
    root.mkdir()
    save(root/'plan.json',spec)
    active=ROOT
    (root/'R0.json').write_bytes(active.contents)
    report=dict(pin=pin,paths={},cycles=[])
    def path(task,method,suffix=''):
        name=task+'-'+method.sha256+suffix
        r,t=episode(root/name,task,method)
        report['paths'][name]=assess(r,t)
        return r,report['paths'][name]
    for i in (1,2):
        task='D'+str(i)
        dev,_=path(task,active)
        candidate=revise(root/('author-'+task),task,active,dev,scenario=scenario)
        q='Q'+str(i)
        path(q,active)
        if candidate is not None:
            (root/f'R{i}.json').write_bytes(candidate.contents)
            path(q,candidate)
        active,receipt=select(root,q,active,candidate,pin,scenario)
        report['cycles'].append(receipt)
    (root/'retained.json').write_bytes(active.contents)
    report['audit']=[path('Q3',ROOT)[1]['hits'],path('Q3',active,'-retained')[1]['hits']]
    save(root/'report.json',report)
    return report
