"""Root-wide reservations. Native execution requires an externally admitted stage."""
import hashlib,sqlite3,json
from pathlib import Path
from decimal import Decimal
import httpx
from core.revision_adapter import H,m,t,require,REGISTRY as REGISTRY
from core.selection import continuous as c
from scripts.continuous_research_replay import APPROVAL

COST=Decimal('0.3854336')
def limit(author):
    count=1 if author else 6
    return dict(APPROVAL,total_tokens=1050624*count,total_worker_seconds=90*count,total_usd=str(count*COST))

def external_authority():
    raise m.CampaignBlocked('unsigned review build: external root and child approval unavailable')

CAPS={**{f'D{i}-active':6 for i in (1,2)},**{f'D{i}-revision':1 for i in (1,2)},
      **{f'Q{i}-{role}':6 for i in (1,2) for role in ('parent','challenger')},
      'Q3-original':6,'Q3-retained':6}

from dataclasses import dataclass
from contextvars import ContextVar

_admitted=ContextVar("trusted_stage",default=None)

@dataclass(frozen=True)
class Admission:
    root: str
    child: str
    stage: str
    folder: Path
    claim: Path
    receipt: str
    def check(self,root,folder,child=None,stage=None):
        require(_admitted.get() is self)
        require(root==self.root and folder==self.folder and folder==folder.resolve()
                and not self.claim.is_symlink() and m.file_hash(self.claim)==self.receipt)
        if child is not None: require(child==self.child and stage==self.stage)

def _transport_failure_metadata(result):
    """Return bounded categories only; never carry raw provider payloads or IDs."""
    def category(key, allowed):
        value = result.get(key)
        if value is None:
            return None
        return value if type(value) is str and value in allowed else 'other'

    code = result.get('http_status')
    retry = result.get('retry_allowed')
    return {
        'status': category('status', {'complete','worker_failed','timeout','budget_violation',
                                     'response_too_large','missing_final_message','malformed_response'}),
        'stage': category('stage', {'pre_post','catalog','generation','close','dispatch_identity','key_presence'}),
        'http_method': category('http_method', {'none','GET','POST'}),
        'http_status': code if type(code) is int and 100 <= code <= 599 else None,
        'retry_allowed': retry if type(retry) is bool else None,
        'error_type': category('error_type', {'HTTPStatusError','ConnectError','ConnectTimeout','ReadError',
            'ReadTimeout','WriteError','WriteTimeout','PoolTimeout','TimeoutError','RemoteProtocolError',
            'ProtocolError','RequestError','DecodingError','JSONDecodeError','ValueError','TypeError',
            'KeyError','AttributeError','RecursionError','CampaignBlocked','SSLError'}),
        'reason': category('provider_reason', {'unexpected_model_or_provider','missing_usage','invalid_usage',
            'missing_provider_cost','invalid_provider_cost','unexpected_choice_count'}),
        'provider_present': result.get('provider') is not None,
        'provider_matches': result.get('provider') == 'KT',
        'response_id_present': result.get('provider_response_id') is not None,
        'usage_present': result.get('usage') is not None,
        'cost_present': result.get('provider_cost_usd') is not None,
    }


class Ledger:
    def __init__(self,folder,root,handler,*,permit=None,previous=None):
        self.permit=permit
        require(callable(handler) and permit is None)
        self.handler,self.root,self.folder=handler,root,folder
        self.db=folder/'global.sqlite3'
        if previous is not None:
            self.inode=c._regular_identity(self.db)
            self.count=previous
            with self.transaction() as db:
                require(not db.execute('SELECT 1 FROM calls WHERE receipt IS NULL').fetchone())
            return
        folder.mkdir(mode=0o700)
        with sqlite3.connect(self.db) as db:
            db.execute('CREATE TABLE calls(stage TEXT,call TEXT,dispatch TEXT UNIQUE,wire TEXT,charge TEXT UNIQUE,receipt TEXT,cost TEXT,PRIMARY KEY(stage,call))')
        self.inode=c._regular_identity(self.db)
        self.count=0
        c._sync_directory(folder)
    def transaction(self):
        require(c._regular_identity(self.db)==self.inode)
        db=sqlite3.connect(self.db)
        db.execute('BEGIN IMMEDIATE')
        require(db.execute('SELECT count(*) FROM calls').fetchone()[0]==self.count)
        return db
    def ready(self,stage,cap):
        require(stage in CAPS and cap==CAPS[stage])
        with self.transaction() as db:
            require((self.count+1)*COST<=Decimal('19.27168') and self.count<50 and not db.execute('SELECT 1 FROM calls WHERE receipt IS NULL').fetchone())
            require(db.execute('SELECT count(*) FROM calls WHERE stage=?',(stage,)).fetchone()[0]<cap)
    def reserve(self,stage,call,digest):
        with self.transaction() as db:
            require((self.count+1)*COST<=Decimal('19.27168') and self.count<50 and not db.execute('SELECT 1 FROM calls WHERE receipt IS NULL').fetchone())
            require(stage in CAPS and db.execute('SELECT count(*) FROM calls WHERE stage=?',(stage,)).fetchone()[0]<CAPS[stage])
            db.execute('INSERT INTO calls(stage,call,dispatch) VALUES(?,?,?)',(stage,call,digest))
        self.count+=1
    def post(self,digest,body):
        with self.transaction() as db:
            require(db.execute('UPDATE calls SET wire=? WHERE dispatch=? AND wire IS NULL AND receipt IS NULL',
                               (hashlib.sha256(body).hexdigest(),digest)).rowcount==1)
    def settle(self,digest,result,journal):
        if result.get('status') != 'complete' or result.get('provider') != 'KT':
            journal.append('native_transport_failure_metadata', {
                'dispatch_sha256':digest,'diagnostic':_transport_failure_metadata(result),
            })
        require(result.get('provider')=='KT')
        m._require_metered_result(result,digest)
        c._Tape(journal,limit(True))._meter(result,t.budget_reservation(limit(True),0))
        with self.transaction() as db:
            require(db.execute('UPDATE calls SET charge=?,receipt=?,cost=? WHERE dispatch=? AND wire IS NOT NULL AND receipt IS NULL',
                    (result['provider_response_id'],H(result),result['provider_cost_usd'],digest)).rowcount==1)
    def verify(self,stage,j):
        with self.transaction() as db:
            rows=dict(db.execute('SELECT call,receipt FROM calls WHERE stage=?',(stage,)))
        settled=j.read('worker_settled')
        require(len(rows)==len(settled)==len(j.read('dispatch_intent')) and rows and
                rows=={e['payload']['call_id']:H(e['payload']['result']) for e in settled})

class Boundary:
    def __init__(self,ledger,plan,path,stack):
        self.l,self.plan,self.path,self.stack=ledger,plan,path,stack
        self.author=plan['role']=='revision'
        self.stage=plan['task']+'-'+plan['role']
        self.pin=plan['plan_sha256']
        self.route=limit(self.author)
    def bound(self):
        p=self.plan
        require(p['root']==self.l.root and p['approval']==self.route and p['paid_execution']==c.paid_execution(self.path)
                and H({k:v for k,v in p.items() if k!='plan_sha256'})==self.pin and p['plan_sha256']==self.pin
                and (self.path.parent/(self.stage+'.json')).read_bytes()==m.canonical_json_bytes(p))
        for name,digest in p['files'].items():
            require(m.file_hash(Path(__file__).resolve().parents[1]/name)==digest)
        if self.l.handler is None:
            require(m.file_hash(self.path.parent/'root.json')==self.l.root)
            require(type(self.l.permit) is Admission)
            self.l.permit.check(self.l.root,self.path.parent,self.pin,self.stage)
    def options(self,digest,approval):
        self.bound()
        require(self.digest==digest and approval==self.route)
        require(callable(self.l.handler))
        return {'event_hooks':{'request':[self.claim]},'transport':httpx.MockTransport(self.l.handler)}
    def before(self,call,a,q):
        self.bound()
        require(H(a)==self.plan['researcher_sha256'] and (q['phase']=='self_revision')==self.author)
        self.l.ready(self.stage,1 if self.author else 6)
        self.call,self.agent,self.request=call,H(a),H(q)
        self.info=dict(call_id=call,source=self.plan['source'],plan_sha256=self.pin,reasoning_effort='medium')
        self.digest=t._native_dispatch_digest(a,q,**self.info)
        self.token=self.stack.enter_context(t._prepare_scoped(self.route,agent=a,request=q,scope=self,**self.info))
        require(self.token.provider=='KT')
        self.l.reserve(self.stage,call,self.digest)
    async def claim(self,req):
        if req.method=='GET': return
        self.bound()
        require(req.method=='POST' and str(req.url)==t.NATIVE_TRANSPORT_POLICY['base_url']+'chat/completions')
        j=m.CampaignJournal(self.path)
        intent,=j.find('dispatch_intent','call_id',self.call)
        row=intent['payload']
        require(row['request_sha256']==self.request and row['agent_hash']==self.agent)
        claim=Path(self.plan['paid_execution']['claim'])/'once.jsonl'
        require(json.loads(claim.read_bytes().splitlines()[-1])==dict(intent_sha256=H(intent)))
        body=t._strict_optional_json(req.content)
        require(body['messages'][1]['content']==m.canonical_json_bytes(dict(agent=row['agent'],request=row['request'])).decode()
                and body['model']==self.route['model'] and body['provider']['only']==['kt/mxfp4']
                and body['provider']['allow_fallbacks'] is False and body['max_tokens']==2048)
        require(H(body['response_format']['json_schema']['schema'])==H(t._openrouter_schema(row['request']))
                and body['reasoning']=={'effort':'medium','exclude':True}
                and body['provider']['max_price']==dict(prompt=.35,completion=9,request=0))
        if self.plan.get("purpose") == "method-memory-native/v1":
            from core.method_revision_native import AUTHOR_REQUEST_BYTES
            cap = self.plan.get("author_request_bytes")
            require(cap == row["request"].get("author_request_bytes")
                    and cap in (None, AUTHOR_REQUEST_BYTES)
                    and len(body["messages"][1]["content"].encode()) <= (cap or m.MAX_REQUEST_BYTES))
            require(self.author and row['call_id'] == self.plan['call']
                    and H(row['request']) == self.plan['request']
                    and H(body['response_format']['json_schema']['schema']) == self.plan['schema']
                    and hashlib.sha256(req.content).hexdigest() == self.plan['wire'])
        self.l.post(self.digest,req.content)
    def check(self,a,q,runtime):
        self.bound()
        require(self.author and q['phase']=='self_revision' and self.token is runtime['native_transport']
                and H(q)==self.request and H(a)==self.agent and not self.token.consumed)
        if "author_request_bytes" in q or "author_plan" in runtime:
            from core.method_revision_native import AUTHOR_REQUEST_BYTES, MODE
            require(self.plan.get("purpose") == q.get("mode") == MODE
                    and self.plan.get("author_request_bytes") == q.get("author_request_bytes") == AUTHOR_REQUEST_BYTES
                    and runtime.get("author_plan") == self.plan)
    def worker(self,a,q,*,runtime,worker_dir):
        self.bound()
        require(H(a)==self.agent and H(q)==self.request)
        rt=dict(runtime,native_transport=self.token,native_plan_sha256=self.pin,native_source=self.info['source'],
                native_call_id=self.call,recurrent_stage=True)
        out=t._invoke_shared(a,q,runtime=rt,worker_dir=worker_dir,revision=self if self.author else None)
        self.l.settle(self.digest,out,m.CampaignJournal(self.path))
        return out
