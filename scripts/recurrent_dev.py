"""Opt-in recurrent research fixture; no live execution authority."""
import json,tempfile
from pathlib import Path
from contextlib import ExitStack
from importlib.metadata import version
from core.recurrent_stage import Ledger,Boundary,H,m,c,require,limit,t
from core.revision_adapter import derive,ResearcherArtifact
from scripts import continuous_research_replay as n
from core.selection import composable_continuous as cmp
from core.price_volume_research import research_utility

BASE=Path(__file__).resolve().parents[1]
R0=ResearcherArtifact((BASE/'research/archive/2026-12-27/composable_step2/frozen_m1.json.txt').read_bytes())
TASKS=('D1','Q1','D2','Q2','Q3')
FILES=('scripts/stage_entry.py','scripts/recurrent_dev.py','scripts/continuous_research_replay.py','core/recurrent_stage.py',
       'core/revision_adapter.py','core/price_volume_model.py','core/price_volume_agents.py',
       'core/selection/continuous.py','core/selection/composable_continuous.py','core/entry_expression.py',
       'core/price_volume_research.py','core/backtest_fills.py','core/price_volume_episodes.py',
       'core/recurrent_learning_assessment.py','core/recurrent_neutral_evaluation.py','core/recurrent_decision_voi.py','core/researcher_method_contract.py')
def save(path,obj):
    with path.open('xb') as f: f.write(m.canonical_json_bytes(obj))

def root(worlds,output,fixture=False,*,evidence_provenance=False):
    require(fixture and type(evidence_provenance) is bool)
    require(R0.sha256==n.RESEARCHER and output.is_absolute() and output==output.resolve())
    refs={k:c.plan_composable_replay(*worlds[k],R0) for k in TASKS}
    require(all(v['max_dispatches']==6 for v in refs.values()))
    spec = dict(schema='recurrent-development/v1',unsigned=True,output=str(output),
        registry='synthetic',order=TASKS,tasks=refs,original=R0.sha256,
        files={f:m.file_hash(BASE/f) for f in FILES},runtime='offline-mock-fixture',
        versions={p:version(p) for p in ('httpx','httpcore','certifi','h11','anyio')},
        roles=['D-active','D-revision','Q-parent','Q-challenger','Q3-original','Q3-retained'],
        caps=dict(paths=8,authors=2,calls=50,usd='19.27168',per_path=limit(False),per_revision=limit(True)),
        source_overlay='public-offline-fixture/v1',
        conditional='D1 then D2, revision from own verified settled receipts only. Distinct valid methods enter paired Q. Audit distinct retained only. Exclusive claims and root ledger, no resumption.',
        provider='KT',effort='medium',fallback=False,retry=False,transport=t.NATIVE_TRANSPORT_POLICY,
        evidence_bytes=cmp.MATCHED_BASE_BYTES,grammar_bytes=cmp.EXTRA_GRAMMAR_BYTES,capital=100000,
        gate='Both changed twice. Same metric, direction and minimum. No new invalids, one strict support win and no loss. Q3 audit only.')
    if evidence_provenance:
        spec['evidence_provenance'] = c.ep.SCHEMA
        source = 'core/selection/evidence_provenance.py'
        spec['files'][source] = m.file_hash(BASE/source)
    return spec

def summarize(result,tape):
    actions={x['activation']:x for x in result['commitments']}
    require(len(tape)==2 and H(result['settlements'])==result['settlement_sha256'])
    rows=[]
    for i,rec in enumerate(tape,1):
        actual=result['settlements'][i]
        decision=actions.get(rec['start'])
        require(rec['window']==i and rec['input_prefix_sha256']==actual['input_prefix_sha256']
                and rec['outcomes']['candidate']['metrics']==actual['portfolio'])
        if decision is None:
            require(rec['decision_sha256'] is None)
            rows.append(None)
            continue
        require(H(decision)==rec['decision_sha256'] and
                decision['after_settlement_sha256']==H(result['settlements'][i-1]))
        change=any(rec['candidate_'+k]!=rec['incumbent_'+k] for k in ('policy_hash','entries_enabled'))
        if not change:
            require(actual['previous_prediction_outcome']['verdict']=='inconclusive')
            rows.append(None)
            continue
        pred=decision['choice']['prediction']
        outcome=m._hypothesis_outcome({'response':{'prediction':pred}},
                 research_utility(rec['outcomes']['continue']['metrics'],actual['portfolio']))
        require(outcome==actual['previous_prediction_outcome'])
        rows.append(dict(semantics=[pred[k] for k in ('metric','direction','minimum_effect')],
                         verdict=outcome['verdict'],decision=H(decision),receipt=H(rec)))
    return rows

def compare(left,right):
    require(left['task']==right['task'] and left['world']==right['world'] and left['opening']==right['opening'])
    if any(b>a for a,b in zip(left['errors'],right['errors'],strict=True)):return 'retain-errors'
    wins=[]
    for a,b in zip(left['rows'],right['rows'],strict=True):
        if not a or not b or a['semantics']!=b['semantics'] or any(x['verdict'] not in ('supported','rejected') for x in (a,b)):
            return 'incomparable'
        wins.append(int(b['verdict']=='supported')-int(a['verdict']=='supported'))
    return 'accept' if len(wins)==2 and min(wins)>=0 and max(wins)>0 else 'retain'

class Run:
    def __init__(self,worlds,reveal,folder,handler=None,*,evidence_provenance=False):
        require(callable(handler))
        self.worlds,self.reveal,self.folder=worlds,reveal,folder
        self.spec=root(worlds,folder,fixture=handler is not None,evidence_provenance=evidence_provenance)
        self.pin=H(self.spec)
        self.l=Ledger(folder,self.pin,handler)
        save(folder/'root.json',self.spec)
        self.active=R0
        self.seals={}
    def check_root(self):
        selected = self.spec.get('evidence_provenance') == c.ep.SCHEMA
        require(H(root(self.worlds,self.folder,self.l.handler is not None,evidence_provenance=selected))==self.pin
                and m.file_hash(self.folder/'root.json')==self.pin)
    def child(self,task,role,a,extra):
        self.check_root()
        stage=task+'-'+role
        path=self.folder/stage
        source=dict(root=self.pin,role=role,task=task,files=self.spec['files'])
        plan=dict(root=self.pin,role=role,task=task,source=source,files=self.spec['files'],
            researcher_sha256=a.sha256,paid_execution=c.paid_execution(path),approval=limit(role=='revision'))
        extra=dict(extra)
        require(extra.pop('researcher_sha256',a.sha256)==a.sha256)
        require(not set(plan).intersection(extra) and 'plan_sha256' not in extra)
        plan.update(extra)
        return self.finish_plan(path,stage,plan)
    def finish_plan(self,path,stage,plan):
        plan['plan_sha256']=H(plan)
        save(self.folder/(stage+'.json'),plan)
        return path,plan
    def path(self,task,role,a):
        warm,w=self.worlds[task]
        ref=c.plan_composable_replay(warm,w,a)
        ref.pop('plan_sha256')
        ref.update(mode=c.NATIVE_COMPOSABLE_MODE,matched_evidence_bytes=cmp.MATCHED_BASE_BYTES,
            grammar_request_bytes=cmp.EXTRA_GRAMMAR_BYTES,max_provider_cost_usd=limit(False)['total_usd'],
            route=dict(model=limit(False)['model'],endpoint='kt/mxfp4',reasoning_effort='medium',allow_fallbacks=False))
        if self.spec.get('evidence_provenance') == c.ep.SCHEMA:
            ref = c.enable_evidence_provenance(ref)
            ref.pop('plan_sha256')
        path,p=self.child(task,role,a,ref)
        def forbidden(*args,**kwargs):raise m.CampaignBlocked('incomplete journal')
        def execute(replay):
            with ExitStack() as stack:
                b=Boundary(self.l,p,path,stack)
                return c._run_locked(path,p,warm,w,a,p['plan_sha256'],self.reveal[task],
                    forbidden if replay else b.worker,self.folder/'scratch',p['approval'],forbidden if replay else b.before)
        result=execute(False)
        j=m.CampaignJournal(path)
        before=m.file_hash(j.database)
        require(H(execute(True))==H(result) and m.file_hash(j.database)==before)
        self.l.verify(task+'-'+role,j)
        def events(kind):return [x['payload'] for x in j.read(kind)]
        tape=events('composable_assessor_receipt')
        rejects=events('continuous_rejected_commitment')
        invalid=[x for x in events('continuous_probe') if x['status']=='invalid']
        report=dict(task=task,role=role,parent=a.sha256,world=H(self.spec['tasks'][task]),opening=H(result['settlements'][0]),
            journal=before,plan=p['plan_sha256'],rows=summarize(result,tape),tape=H(tape),result=H(result),
            errors=[len(rejects),len(result['carry_forwards']),len(invalid)],
            typed_rejections=[x['reason'] for x in rejects+invalid],
            coverage=result['decision_coverage'],metrics={s:v['metrics'] for s,v in result['account'].items()},
            exposure={s:sum(d['exposure'] for d in v['daily_equity'])/len(v['daily_equity']) for s,v in result['account'].items()})
        self.seals[(task,role)]=H(report)
        save(path/'report.json',report)
        from core.recurrent_learning_assessment import path_assessment,pair_assessment
        side=path_assessment(p,report,j.database.read_bytes(),a.contents)
        save(path/'learning-assessment.json',side)
        prior_role={'challenger':'parent','retained':'original'}.get(role)
        if prior_role is not None:
            previous=self.folder/(task+'-'+prior_role)
            old=json.loads((previous/'report.json').read_bytes())
            old_side=json.loads((previous/'learning-assessment.json').read_bytes())
            save(path/'learning-pair-assessment.json',pair_assessment(old,report,old_side,side,compare(old,report)))
        return report
    def evidence(self,task):
        require(task in ('D1','D2'))
        path=self.folder/(task+'-active')
        report=json.loads((path/'report.json').read_bytes())
        j=m.CampaignJournal(path)
        require(H(report)==self.seals[task,'active'] and report['parent']==self.active.sha256
                and report['journal']==m.file_hash(j.database) and report['task']==task)
        settled=[x['payload'] for x in j.read('continuous_settled')]
        decisions={x['payload']['activation']:x['payload'] for x in j.read('continuous_committed')}
        rows=[]
        for i,s in enumerate(settled[1:],1):
            if s['start'] not in decisions:continue
            d=decisions[s['start']]
            require(d['after_settlement_sha256']==H(settled[i-1]))
            rows.append(dict(evidence_id=f'{task}:settled:{i}:{H(s)}',forecast=d['choice']['prediction'],
                             outcome=s['previous_prediction_outcome']))
        return rows
    def author_record(self,task,a,rows):
        return m.CampaignJournal(self.folder/(task+'-author-record'),create_identity=dict(parent=a.sha256,dev=H(rows)))
    def author(self,task):
        rows=self.evidence(task)
        if len(rows)!=2:return None
        a=self.active
        def dispatch(journal,*,call_id,agent,request,runtime,worker):
            require(self.evidence(task)==rows and agent==a.agent)
            seal=derive(self.pin,task,agent,rows,call_id,request)
            path,p=self.child(task,'revision',a,dict(dev=self.seals[task,'active'],request=H(request),
                schema=seal['schema'],call=call_id,purpose='revision/v1',evidence=H(rows)))
            with c._paid_journal(path,p) as (j,identity,mark),ExitStack() as stack:
                require(journal.database==scratch.database)
                b=Boundary(self.l,p,path,stack)
                def before():
                    require(self.evidence(task)==rows and H(request)==p['request'])
                    b.before(call_id,agent,request)
                def send(*args,**kwargs):
                    mark()
                    return b.worker(*args,**kwargs)
                result=m._dispatch_once(j,call_id=call_id,agent=agent,request=request,runtime=runtime,
                                       worker=send,comparison_limit=1,before_dispatch=before)
                self.l.verify(b.stage,j)
                return result
        # Build the exact request through the native API before creating the paid journal.
        scratch=self.author_record(task,a,rows)
        v=m._revision_call(scratch,agent=a.agent,generation=int(task[1]),
             active_record=dict(development=[dict(proposal_summaries=rows)]),
             selection_verdict=dict(decision='development_evidence'),worker=None,dispatch=dispatch,
             runtime=dict(approval=limit(True),model=limit(True)['model'],reasoning_effort='medium',
                          worker_dir_factory=lambda:tempfile.mkdtemp(dir=self.folder/'scratch'),cleanup_worker_dirs=True))
        if not v['valid']:return None
        child=ResearcherArtifact.from_agent(v['candidate_agent'])
        require(child.sha256==v['candidate_agent_hash'] and child.agent['parent_agent_hash']==a.sha256)
        return child
    def run(self):
        (self.folder/'scratch').mkdir()
        def method(a):return H([a.agent['instruction'],a.agent['research_notes']])
        seen={method(R0)}
        report=[]
        for i in ('1','2'):
            d,q='D'+i,'Q'+i
            self.path(d,'active',self.active)
            child=self.author(d)
            decision='skip'
            if child and method(child) not in seen:
                seen.add(method(child))
                left=self.path(q,'parent',self.active)
                right=self.path(q,'challenger',child)
                require(H(left)==self.seals[q,'parent'] and H(right)==self.seals[q,'challenger'])
                decision=compare(left,right)
                if decision=='accept':self.active=child
            gate=dict(stage=q,decision=decision,retained=self.active.sha256,
                evidence={role:digest for (name,role),digest in self.seals.items() if name==q},
                proposal=None if child is None else child.sha256)
            save(self.folder/(q+'-gate.json'),gate)
            report.append(gate)
        if self.active.sha256!=R0.sha256:
            self.path('Q3','original',R0)
            self.path('Q3','retained',self.active)
        with self.l.transaction() as db:
            costs=[t.Decimal(x[0]) for x in db.execute('SELECT cost FROM calls')]
        summary=dict(gates=report,audit=self.active.sha256!=R0.sha256,calls=len(costs),cost=str(sum(costs)))
        save(self.folder/'summary.json',summary)
        return summary

