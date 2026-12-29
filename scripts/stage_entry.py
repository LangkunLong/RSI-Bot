"""Offline staged recurrent fixture only; no external execution authority."""
import re, sqlite3, difflib
from core.recurrent_stage import Admission,CAPS
from scripts.recurrent_dev import Run,Ledger,c,m,t,H,root,save,require,R0,ResearcherArtifact

RUNTIME=dict(task='synthetic-fixture',runtime='offline-mock',config='fixture-only',version='1')
def read(p):
    return t._strict_optional_json(p.read_bytes())

def inventory(folder):
    files={}
    for p in sorted(folder.rglob('*')):
        require(not p.is_symlink())
        if p.is_file() and not (p.parent==folder and re.fullmatch(r'close-[0-9]+.json',p.name)):
            files[str(p.relative_to(folder))]=[m.file_hash(p),list(c._regular_identity(p))]
    return files

def closure(folder,pin):
    if not folder.exists():return [],pin,0
    require(m.file_hash(folder/'root.json')==pin)
    chain=[]
    paid=[]
    previous=pin
    for i in range(len(list(folder.glob('close-*.json')))):
        rec=read(folder/f'close-{i}.json')
        require(rec['previous']==previous and rec['stage'] in CAPS and rec['stage'] not in chain)
        name=rec['stage']
        sealed=read(folder/(name+'.json'))
        require(sealed['root']==pin and sealed['previous']==previous and sealed['ordinal']==i
                and sealed['plan_sha256']==H({k:v for k,v in sealed.items() if k!='plan_sha256'}))
        require(read(folder/(name+'.intent'))==dict(pin=sealed['plan_sha256'],prior=previous))
        if rec.get('disposition')=='scope-reject':
            refusal=read(folder/(name+'.authority'))
            require(name in ('Q1-parent','Q2-parent') and chain[-1]=='D'+name[1]+'-revision'
                    and refusal['decision']=='scope-reject' and refusal['reason'] in REASONS
                    and refusal['candidate']==sealed['scope_review'] and refusal['parent']==sealed['lineage']
                    and refusal['child_sha256']==sealed['plan_sha256'] and H(refusal)==rec['authority']
                    and not (folder/name).exists() and rec['count']==read(folder/f'close-{i-1}.json')['count'])
        else:paid.append(name)
        chain.append(name)
        previous=H(rec)
    require(chain and rec['inventory']==inventory(folder))
    with sqlite3.connect((folder/'global.sqlite3').as_uri()+'?immutable=1',uri=True) as db:
        data=db.execute('SELECT stage,call,dispatch,wire,charge,receipt,cost FROM calls').fetchall()
    require(len(data)==rec['count']<=50 and all(all(x) for x in data))
    require(set(x[0] for x in data)==set(paid) and all(sum(x[0]==s for x in data)<=CAPS[s] for s in paid))
    for stage in paid:
        j=m.CampaignJournal(folder/stage)
        actual={e['payload']['call_id']:H(e['payload']['result']) for e in j.read('worker_settled')}
        require(len(actual)==len(j.read('dispatch_intent'))==len(j.read('worker_settled'))
                and actual=={x[1]:x[5] for x in data if x[0]==stage})
    return chain,previous,len(data)

def scoped(parent,child,ids):
    a,b=parent.agent,child.agent
    require(b['parent_agent_hash']==parent.sha256)
    require(m.validate_agent_revision(b,parent=a,evidence_ids=frozenset(ids))==b)
    # Reject explicit task references, outcome numbers or edits to fixed controls.
    # Free-text meaning also requires external method-only review before a Q pair.
    changes=[]
    for k in ('instruction','research_notes'):
        for op,i,j,u,v in difflib.SequenceMatcher(None,a[k],b[k],autojunk=False).get_opcodes():
            if op!='equal':
                for text,lo,hi in ((a[k],i,j),(b[k],u,v)):
                    if lo==hi:continue
                    while lo and text[lo-1].isalnum():lo-=1
                    while hi<len(text) and text[hi].isalnum():hi+=1
                    changes.append(text[lo:hi])
    return bool(changes) and not re.search(r'\d|[%$]|\b(?:buy|sell|trade|entry|exit|policy|risk|threshold|leverage|schema|model|provider|evaluator|budget|role|override|ignore|output|ticker|quarter|settled|position|capital|allocation|drawdown|portfolio|profit|return|returns|holdings|execution|commission|leverage|prompt|system|json|answer|benchmark|scoring|score|strategy|trade|orders|trading)\b',
                                         ' '.join(changes),re.I)

class Preview(Exception):pass
class Empty:
    def read(self,kind):
        require(kind=='proposal_evaluated')
        return []

class Steps(Run):
    def __init__(self,worlds,folder,*,fixture=None):
        require(fixture is not None and callable(fixture[1]))
        self.folder,self.worlds,self.fixture=folder,worlds,fixture
        require(folder.is_absolute() and folder==folder.resolve() and not folder.is_symlink())
        self.spec=root(worlds,folder,fixture is not None)
        self.spec.update(schema='external-stage/v2',rejection_reasons=sorted(REASONS),platform=RUNTIME,caps_by_stage=CAPS,
                         custody='mock',scope='structural + external method-only review')
        self.pin=H(self.spec)
        self.done,self.prev,self.count=closure(folder,self.pin)
        self.preview=True
        self.active=R0
        self.seals={}
        self.current=None
        self.gates=[]
        self.pending_scope=None
        self.reveal=fixture[0]
    def check_root(self):
        require(H(self.spec)==self.pin)
        if not self.preview:require(m.file_hash(self.folder/'root.json')==self.pin)
    def author_record(self,task,a,rows):
        return Empty() if self.preview else super().author_record(task,a,rows)
    def finish_plan(self,path,stage,p):
        require(stage in CAPS and stage not in self.done and not path.exists())
        p.update(previous=self.prev,ordinal=len(self.done),lineage=self.active.sha256,
                 gates=self.gates,scope_review=self.pending_scope)
        p['plan_sha256']=H(p)
        if self.preview:raise Preview(p)
        require(p==self.current)
        save(self.folder/(stage+'.json'),p)
        return path,p
    def prior(self,task,role,a):
        name=task+'-'+role
        if name not in self.done:
            self.path(task,role,a)
            raise AssertionError
        self.visited.append(name)
        p=read(self.folder/(name+'.json'))
        row=read(self.folder/name/'report.json')
        require(p['root']==self.pin and p['role']==role and p['task']==task and
                row['parent']==p['researcher_sha256']==a.sha256 and row['plan']==p['plan_sha256']
                and row['journal']==m.file_hash(self.folder/name/'events.sqlite3'))
        self.seals[task,role]=H(row)
        return row
    def sequence(self):
        self.visited=[]
        seen={(R0.agent['instruction'],R0.agent['research_notes'])}
        for i in ('1','2'):
            d,q='D'+i,'Q'+i
            self.prior(d,'active',self.active)
            rows=self.evidence(d)
            if len(rows)!=2:continue
            name=d+'-revision'
            if name not in self.done:
                self.author(d)
                raise AssertionError
            self.visited.append(name)
            rec=read(self.folder/name/'candidate.json')
            if rec is None:continue
            child=ResearcherArtifact.from_agent(rec)
            method=(rec['instruction'],rec['research_notes'])
            if method in seen or not scoped(self.active,child,[x['evidence_id'] for x in rows]):continue
            seen.add(method)
            self.pending_scope=child.sha256
            parent_slot=q+'-parent'
            if parent_slot in self.done:
                closed=read(self.folder/f'close-{self.done.index(parent_slot)}.json')
                if closed.get('disposition')=='scope-reject':
                    refusal=read(self.folder/(parent_slot+'.authority'))
                    require(refusal['candidate']==child.sha256 and refusal['parent']==self.active.sha256)
                    self.visited.append(parent_slot)
                    self.gates.append(dict(task=q,decision='retain-scope',reason=refusal['reason'],
                                           proposal=child.sha256,retained=self.active.sha256))
                    self.pending_scope=None
                    continue
            left=self.prior(q,'parent',self.active)
            right=self.prior(q,'challenger',child)
            from scripts.recurrent_dev import compare
            choice=compare(left,right)
            if choice=='accept':self.active=child
            self.gates.append(dict(task=q,arms=[H(left),H(right)],decision=choice,retained=self.active.sha256))
            self.pending_scope=None
        if self.active.sha256!=R0.sha256:
            self.prior('Q3','original',R0)
            self.prior('Q3','retained',self.active)
    def next(self):
        require(self.preview and self.current is None)
        try:self.sequence()
        except Preview as e:
            self.current=e.args[0]
        require(self.visited==self.done)
        return self.current
    def reject(self,receipt,permit=None):
        p=self.current
        require(self.preview and p and p['task'] in ('Q1','Q2') and p['role']=='parent'
                and p['scope_review'] and p['lineage']==self.active.sha256
                and p['plan_sha256']==H({k:v for k,v in p.items() if k!='plan_sha256'}))
        stage=p['task']+'-parent'
        if self.fixture is None:
            require(type(permit) is Admission and permit.receipt==H(receipt))
            permit.check(self.pin,self.folder,p['plan_sha256'],stage)
        else:require(permit is None)
        check_receipt(self,receipt,True)
        require(closure(self.folder,self.pin)==(self.done,self.prev,self.count))
        self.preview=False
        save(self.folder/(stage+'.intent'),dict(pin=p['plan_sha256'],prior=self.prev))
        save(self.folder/(stage+'.json'),p)
        save(self.folder/(stage+'.authority'),receipt)
        rec=dict(previous=self.prev,stage=stage,count=self.count,inventory=inventory(self.folder),
                 disposition='scope-reject',authority=H(receipt))
        save(self.folder/f'close-{len(self.done)}.json',rec)
        c._sync_directory(self.folder)
        return H(rec)
    def execute(self,permit=None,*,fixture_receipt=None):
        p=self.current
        require(p is not None and self.preview)
        require(p['plan_sha256']==H({k:v for k,v in p.items() if k!='plan_sha256'}) and p['root']==self.pin)
        task,role=p['task'],p['role']
        stage=task+'-'+role
        if self.fixture is None:
            require(type(permit) is Admission and fixture_receipt is None)
            permit.check(self.pin,self.folder,p['plan_sha256'],stage)
        else:
            require(permit is None)
            if fixture_receipt is not None:check_receipt(self,fixture_receipt)
        require(closure(self.folder,self.pin)==(self.done,self.prev,self.count))
        self.preview=False
        self.l=Ledger(self.folder,self.pin,None if self.fixture is None else self.fixture[1],
                      permit=permit,previous=self.count if self.done else None)
        if not self.done:
            save(self.folder/'root.json',self.spec)
            (self.folder/'scratch').mkdir()
        save(self.folder/(stage+'.intent'),dict(pin=p['plan_sha256'],prior=self.prev))
        if permit is not None or fixture_receipt is not None:
            receipt=read(permit.claim) if permit is not None else fixture_receipt
            require(receipt['decision']=='dispatch')
            save(self.folder/(stage+'.authority'),receipt)
            with self.l.transaction() as db:
                db.execute('CREATE TABLE IF NOT EXISTS approvals(stage TEXT PRIMARY KEY,root_owner TEXT,child_owner TEXT UNIQUE,grant_id TEXT UNIQUE,receipt TEXT)')
                db.execute('INSERT INTO approvals VALUES(?,?,?,?,?)',(stage,receipt['root_owner_message_id'],
                    receipt['child_owner_message_id'],receipt['grant_id'],H(receipt)))
        if role=='revision':
            candidate=self.author(task)
            save(self.folder/stage/'candidate.json',candidate.agent if candidate else None)
        else:
            # Only an already derived candidate can be the challenger.
            if role=='challenger':a=ResearcherArtifact.from_agent(read(self.folder/('D'+task[1]+'-revision')/'candidate.json'))
            elif role=='original':a=R0
            else:a=self.active
            self.path(task,role,a)
        require(self.count<self.l.count<=self.count+CAPS[stage])
        rec=dict(previous=self.prev,stage=stage,count=self.l.count,inventory=inventory(self.folder))
        save(self.folder/f'close-{len(self.done)}.json',rec)
        c._sync_directory(self.folder)
        return H(rec)

REASONS={'non-method-change','task-memorization','foreign-evidence','review-unverified'}

def check_receipt(s,g,reject=False):
    p=s.current
    require(isinstance(g,dict) and p is not None)
    require(s.fixture is not None)
    mock=True
    pattern=r'mock-[a-z]+'
    require(isinstance(g.get('root_owner_message_id'),str) and re.fullmatch(pattern,g['root_owner_message_id']))
    require(isinstance(g.get('grant_id'),str) and re.fullmatch(r'mock-[a-z]+' if mock else r'[0-9a-f]{32}',g['grant_id']))
    expected=dict(root_owner_message_id=g['root_owner_message_id'],grant_id=g['grant_id'],
        root_sha256=s.pin,child_sha256=p['plan_sha256'],stage=p['task']+'-'+p['role'],previous=s.prev,
        platform='fixture' if mock else RUNTIME,parent=p['lineage'],candidate=p['scope_review'])
    if reject:
        require(p['role']=='parent' and p['task'] in ('Q1','Q2') and p['scope_review']
                and g.get('reason') in REASONS and g.get('structural_review') is True)
        expected.update(decision='scope-reject',structural_review=True,reason=g['reason'])
    else:
        msg=g.get('child_owner_message_id')
        require(isinstance(msg,str) and re.fullmatch(pattern,msg) and g.get('owner_approved') is True)
        require(not s.done or msg!=g['root_owner_message_id'])
        expected.update(child_owner_message_id=msg,decision='dispatch',owner_approved=True,
                        method_only_reviewed=p['scope_review'])
    require(g==expected)
    for name in s.done:
        old=read(s.folder/(name+'.authority'))
        require(old['root_owner_message_id']==g['root_owner_message_id'] and old['grant_id']!=g['grant_id'])
        if not reject:require(old.get('child_owner_message_id')!=msg)

