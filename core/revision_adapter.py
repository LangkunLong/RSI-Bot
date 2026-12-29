"""Development-only revision lane. No live capability issuer or credential lookup."""
import asyncio, json, sqlite3, tempfile, time
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from pathlib import Path
import httpx
from core import price_volume_agents as m, price_volume_model as t
from core.price_volume_episodes import ResearcherArtifact
from scripts.continuous_research_replay import APPROVAL
from core.selection.continuous import _Tape

H=m.content_hash
PURPOSE='mock-native-revision/v1'
LIMIT=dict(APPROVAL,total_usd='0.3854336',total_tokens=1050624,total_worker_seconds=90)
REGISTRY=H({'fixture':'public-recurrent-development/v1'})

def require(ok):
    if not ok: raise m.CampaignBlocked('revision seal or receipt mismatch')

def source():
    return {n:m.file_hash(Path(__file__).parent/n) for n in
            ('revision_adapter.py','price_volume_model.py','price_volume_agents.py','price_volume_episodes.py')}

def derive(root,role,agent,rows,call_id,q):
    require(role in ('D1','D2') and len(rows)==2)
    g=int(role[1])
    ids=[r['evidence_id'] for r in rows]
    require(all(x.startswith(f'{role}:settled:{i}:') for i,x in enumerate(ids,1)))
    parent=ResearcherArtifact.from_agent(agent).sha256
    require(call_id==f'self_revision:g{g}:{parent}' and q==m._context(q))
    require(q['phase']=='self_revision' and type(q['generation']) is int and q['generation']==g
            and q['parent_agent_hash']==parent and q['development_receipts']==rows
            and q['recent_development_receipts']==[] and q['evidence_ids']==ids
            and q['selection_verdict']=={'decision':'development_evidence'})
    require(len(m.canonical_json_bytes(dict(agent=agent,request=q)))<=16384)
    return dict(purpose=PURPOSE,root=root,registry=REGISTRY,role=role,parent=parent,
                source=source(),request=H(q),evidence=H(rows),call=call_id,approval=H(LIMIT),
                schema=H(t._openrouter_schema(q)),provider='KT',effort='medium')

@dataclass(frozen=True)
class FixtureOnly:
    root: str
    child: str
    directory: Path
    handler: object

@dataclass(frozen=True)
class RevisionToken:
    seal: bytes
    prepared: object
    def check(self,a,q,r):
        child=json.loads(self.seal)
        u=self.prepared
        require(type(u) is t._NativeOpenRouter and r['native_transport'] is u and not u.consumed
                and type(u.client._transport) is httpx.MockTransport and u.provider=='KT'
                and u.key=='' and child['purpose']==PURPOSE and q['phase']=='self_revision'
                and child['source']==source() and H(q)==child['request'] and H(a)==child['parent']
                and r['native_source']==child and r['native_plan_sha256']==H(child)
                and r['native_call_id']==child['call'] and r['reasoning_effort']=='medium'
                and H(r['approval'])==child['approval']==H(LIMIT))

@contextmanager
def prepare_native_revision_openrouter(cap,child,a,q):
    require(type(cap) is FixtureOnly and cap.root==child['root'] and cap.child==H(child))
    require(derive(cap.root,child['role'],a,q['development_receipts'],child['call'],q)==child)
    t.budget_reservation(LIMIT,0)
    started=time.monotonic()
    with asyncio.Runner() as runner:
        client=httpx.AsyncClient(transport=httpx.MockTransport(cap.handler),timeout=90,**t.NATIVE_TRANSPORT_POLICY)
        try:
            response=runner.run(asyncio.wait_for(client.get('models/'+LIMIT['model']+'/endpoints'),90))
            response.raise_for_status()
            provider=t._openrouter_route(response.json(parse_float=t.Decimal),LIMIT,require_zero_request_fee=True)
            require(provider=='KT')
            digest=t._native_dispatch_digest(a,q,call_id=child['call'],source=child,
                plan_sha256=H(child),reasoning_effort='medium')
            yield RevisionToken(m.canonical_json_bytes(child),t._NativeOpenRouter(
                runner,client,provider,H(LIMIT),digest,started,''))
        finally:
            if not client.is_closed: runner.run(client.aclose())

def invoke_native_revision_openrouter(token,a,q,child,worker_dir):
    require(type(token) is RevisionToken)
    runtime=dict(native_transport=token.prepared,native_source=child,native_plan_sha256=H(child),
                 native_call_id=child['call'],approval=LIMIT,reasoning_effort='medium')
    return t._invoke_shared(a,q,runtime=runtime,worker_dir=worker_dir,revision=token)

def ledger(path,child,result=None,check_only=False):
    # Global across this fixture root. Pending blocks all subsequent allocations.
    with sqlite3.connect(path) as db:
        db.execute('BEGIN IMMEDIATE')
        db.execute('CREATE TABLE IF NOT EXISTS calls(role TEXT PRIMARY KEY, seal TEXT UNIQUE, charge TEXT UNIQUE, receipt TEXT)')
        rows=db.execute('SELECT * FROM calls').fetchall()
        key=(child['role'],H(child))
        if result is None:
            require(len(rows)<50 and all(x[2] and x[0]!=key[0] for x in rows))
            if not check_only: db.execute('INSERT INTO calls VALUES(?,?,NULL,NULL)',key)
        else:
            full=(*key,result['provider_response_id'],H(result))
            if check_only: require(full in rows and all(x[2] for x in rows))
            else:
                require((*key,None,None) in rows and all(x[2]!=full[2] for x in rows))
                db.execute('UPDATE calls SET charge=?,receipt=? WHERE role=? AND seal=?',(*full[2:],*key))

def revise(cap,role,parent,rows):
    require(type(cap) is FixtureOnly and role in ('D1','D2') and cap.directory.is_absolute())
    directory=cap.directory/role
    identity=dict(purpose=PURPOSE,root=cap.root,child=cap.child,role=role)
    j=m.CampaignJournal(directory,create_identity=None if directory.exists() else identity)
    require(j.read()[0]['payload']['identity']==identity)
    db=cap.directory/'claims.sqlite3'
    def dispatch(journal,*,call_id,agent,request,runtime,worker):
        child=derive(cap.root,role,agent,rows,call_id,request)
        require(H(child)==cap.child)
        settled,reserved,intent=m._call_events(journal,call_id)
        require(not reserved or intent is not None)
        require(not intent or reserved)
        require(not settled or intent)
        for kind in ('dispatch_intent','reserved','worker_settled','worker_failed'):
            require(len(journal.read(kind))<=1)
        if intent:
            require(intent['request']==request and intent['agent']==agent and
                    intent['budget_reservation']==t.budget_reservation(LIMIT,0))
        if not intent: ledger(db,child,check_only=True)
        with ExitStack() as stack:
            token=None
            def before():
                nonlocal token
                require(derive(cap.root,role,agent,rows,call_id,request)==child)
                token=stack.enter_context(prepare_native_revision_openrouter(cap,child,agent,request))
                ledger(db,child)
            def send(a,q,*,runtime,worker_dir):
                require(len(journal.find('dispatch_intent','call_id',call_id))==1)
                return invoke_native_revision_openrouter(token,a,q,child,worker_dir)
            result=m._dispatch_once(journal,call_id=call_id,agent=agent,request=request,runtime=runtime,
                                   worker=send,comparison_limit=1,before_dispatch=before)
            require(result.get('provider')=='KT')
            _Tape(journal,LIMIT)._meter(result,t.budget_reservation(LIMIT,0))
            ledger(db,child,result,settled is not None)
            return result
    return m._revision_call(j,agent=parent.agent,generation=int(role[1]),
        active_record=dict(development=[dict(proposal_summaries=rows)]),
        selection_verdict=dict(decision='development_evidence'),dispatch=dispatch,worker=None,
        runtime=dict(model=LIMIT['model'],reasoning_effort='medium',approval=LIMIT,
                     worker_dir_factory=lambda:tempfile.mkdtemp(dir=directory),cleanup_worker_dirs=True))
