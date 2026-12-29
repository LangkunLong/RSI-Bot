import unittest,json,tempfile,httpx
from pathlib import Path
from dataclasses import replace
from unittest.mock import patch
from tests import dev_fixture as f
from core import revision_adapter as r
from core.revision_adapter import m,t,H,LIMIT
from core.price_volume_episodes import ResearcherArtifact

class Controls(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.a=ResearcherArtifact(Path('research/archive/2026-12-27/composable_step2/frozen_m1.json.txt').read_bytes())
        with patch.object(f,'ROOT',cls.a), tempfile.TemporaryDirectory() as d:
            p=Path(d)
            result,_=f.episode(p/('D1-'+cls.a.sha256),'D1',cls.a)
            f.verified(p,'D1',cls.a)
            cls.rows=f.evidence('D1',result)
            cls.root=H(['mock',cls.a.sha256,H(cls.rows)])
            def capture(journal,**kw):
                cls.q=kw['request']
                cls.cid=kw['call_id']
                raise StopIteration
            with cls().assertRaises(StopIteration):
                m._revision_call(m.CampaignJournal(p/'author',create_identity={}),agent=cls.a.agent,generation=1,
                   active_record={'development':[{'proposal_summaries':cls.rows}]},
                   selection_verdict={'decision':'development_evidence'},runtime={},dispatch=capture,worker=None)
        cls.child=r.derive(cls.root,'D1',cls.a.agent,cls.rows,cls.cid,cls.q)
    def setUp(self):
        self.guard=patch.object(t,'_openrouter_key',side_effect=AssertionError)
        self.key=self.guard.start()
        self.addCleanup(self.guard.stop)
        self.addCleanup(self.key.assert_not_called)
        self.reset()
    def reset(self):
        d=tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.calls=[]
        self.cap=r.FixtureOnly(self.root,H(self.child),Path(d.name),self.handler)
        self.route=dict(tag=LIMIT['endpoint'],name='KT | '+LIMIT['model_snapshot'],provider_name='KT',
            supported_parameters=['max_tokens','response_format','structured_outputs','reasoning'],
            context_length=1048576,max_completion_tokens=2048,pricing={'prompt':'0.00000035','completion':'0.000009'})
        self.response=dict(instruction=self.a.agent['instruction'],research_notes='Synthetic test only.',
            rationale='Test development evidence.',parent_agent_hash=self.a.sha256,evidence_ids=self.q['evidence_ids'])
        self.content=None
        self.payload=dict(id='charge1',model=LIMIT['model'],provider='KT',usage=dict(prompt_tokens=100,completion_tokens=100,cost=.000935))
        self.fail=None
    def handler(self,req):
        self.calls.append(req.method)
        if req.method=='GET':return httpx.Response(200,json=dict(data=dict(id=LIMIT['model'],endpoints=[self.route])))
        self.raw=req.content
        self.wire=json.loads(req.content)
        if self.fail=='timeout':raise httpx.ReadTimeout('mock')
        if self.fail:return httpx.Response(429)
        return httpx.Response(200,json=dict(**self.payload,choices=[dict(finish_reason='stop',
            message=dict(content=self.content or json.dumps(self.response)))]))
    def go(self):return r.revise(self.cap,'D1',self.a,self.rows)
    def test_valid_replay(self):
        for label in (LIMIT['model'],LIMIT['model_snapshot']):
            self.reset()
            self.payload['model']=label
            v=self.go()
            self.assertTrue(v['valid'])
            self.assertEqual(v,self.go())
            self.assertEqual(self.calls,['GET','POST'])
            self.assertEqual(self.wire['response_format']['json_schema']['schema'],t._openrouter_schema(self.q))
            self.assertEqual(self.wire['messages'][1]['content'].encode(),m.canonical_json_bytes(dict(agent=self.a.agent,request=self.q)))
            self.assertFalse(self.wire['provider']['allow_fallbacks'])
            self.assertEqual(self.wire['provider']['only'],['kt/mxfp4'])
            self.assertEqual(self.wire['max_tokens'],2048)
    def test_authority(self):
        for cap in (None,replace(self.cap,root='stale'),replace(self.cap,child='other'),self.cap):
            with self.assertRaises(m.CampaignBlocked):r.revise(cap,'Q1' if cap is self.cap else 'D1',self.a,self.rows)
        self.assertFalse(self.calls)
    def test_request(self):
        for key,x in [('phase','continuous_probe'),('phase','fixture'),('phase','unknown'),('generation',2),
                      ('parent_agent_hash','other'),('context_sha256','other'),('evidence_ids',['Q1']),
                      ('selection_verdict',{}),('revision_task','x'*17000),('recent_development_receipts',[{}])]:
            q=dict(self.q,**{key:x})
            if key!='context_sha256':q=m._context(q)
            with self.assertRaises(m.CampaignBlocked):r.derive(self.root,'D1',self.a.agent,self.rows,self.cid,q)
        with self.assertRaises(m.CampaignBlocked):r.derive(self.root,'D1',self.a.agent,self.rows,'other',self.q)
        for key in ('source','request','approval','role','provider','parent','evidence'):
            with self.assertRaises(m.CampaignBlocked):
                with r.prepare_native_revision_openrouter(self.cap,dict(self.child,**{key:'foreign'}),self.a.agent,self.q):pass
        self.assertFalse(self.calls)
    def test_catalog(self):
        for changes in [dict(provider_name='wrong'),dict(name='wrong'),dict(tag='wrong'),dict(pricing=dict(self.route['pricing'],request='1'))]:
            self.reset();self.route.update(changes)
            with self.assertRaises((ValueError,m.CampaignBlocked)):self.go()
            self.assertEqual(self.calls,['GET'])
    def test_receipts(self):
        for change in [dict(model='wrong'),dict(provider='other'),dict(usage=None),dict(usage=dict(self.payload['usage'],cost=1)),
                       dict(usage=dict(self.payload['usage'],completion_tokens=2049)),dict(id='')]:
            self.reset();self.payload.update(change)
            with self.assertRaises(m.CampaignBlocked):self.go()
            self.assertEqual(self.calls,['GET','POST'])
    def test_invalid(self):
        for text in ['{"a":1,"a":2}','{"x":NaN}','x'*50000,'{}']+[json.dumps(dict(self.response,**opts))
            for opts in [dict(parent_agent_hash='wrong'),dict(evidence_ids=['Q2']),dict(research_notes='a'*6001),dict(extra=True)]]:
            self.reset();self.content=text
            self.assertFalse(self.go()['valid'])
            self.assertEqual(self.calls,['GET','POST'])
    def test_uncertain(self):
        for err in ('timeout','429'):
            self.reset();self.fail=err
            for _ in range(2):
                with self.assertRaises(m.CampaignBlocked):self.go()
            self.assertEqual(self.calls,['GET','POST'])
        self.reset()
        r.ledger(self.cap.directory/'claims.sqlite3',self.child)
        with self.assertRaises(m.CampaignBlocked):self.go()
        self.assertFalse(self.calls)
    def test_token(self):
        with r.prepare_native_revision_openrouter(self.cap,self.child,self.a.agent,self.q) as token:
            runtime=dict(native_transport=token.prepared,native_source=self.child,native_plan_sha256=H(self.child),
                    native_call_id=self.cid,approval=LIMIT,reasoning_effort='medium')
            self.assertEqual(t.invoke_openrouter(self.a.agent,self.q,runtime=runtime,worker_dir=None)['status'],'worker_failed')
            for q in (dict(self.q,phase='continuous_probe'),dict(self.q,revision_task='other')):
                with self.assertRaises(m.CampaignBlocked):r.invoke_native_revision_openrouter(token,self.a.agent,q,self.child,None)
            self.assertEqual(self.calls,['GET'])
            token.prepared.consumed=True
            with self.assertRaises(m.CampaignBlocked):r.invoke_native_revision_openrouter(token,self.a.agent,self.q,self.child,None)
    def test_original_wire(self):
        from tests import original_sender
        import asyncio,hashlib,time
        wires=[]
        for mod in (original_sender,t):
            q=m._context(dict(phase='continuous_commit',experiment_contract=m.CONTINUOUS_CONTRACT,
                              evidence_ids=['window:0:settled']))
            info=dict(call_id='continuous',source={'mock':True},plan_sha256=self.root,reasoning_effort='medium')
            with asyncio.Runner() as runner:
                client=httpx.AsyncClient(transport=httpx.MockTransport(self.handler),**mod.NATIVE_TRANSPORT_POLICY)
                native=mod._NativeOpenRouter(runner,client,'KT',H(LIMIT),mod._native_dispatch_digest(self.a.agent,q,**info),time.monotonic(),'')
                runtime=dict(native_transport=native,native_source=info['source'],native_plan_sha256=self.root,
                             native_call_id='continuous',approval=LIMIT,reasoning_effort='medium')
                self.assertEqual(mod.invoke_openrouter(self.a.agent,q,runtime=runtime,worker_dir=None)['status'],'complete')
                wires.append(self.raw)
        self.assertEqual(wires[0],wires[1])
        print('Original and candidate continuous body SHA256',hashlib.sha256(wires[0]).hexdigest())
    def test_duplicate_charge_and_limit(self):
        db=self.cap.directory/'claims.sqlite3'
        charge=dict(provider_response_id='same')
        r.ledger(db,self.child)
        r.ledger(db,self.child,charge)
        other=dict(self.child,role='D2')
        r.ledger(db,other)
        with self.assertRaises(m.CampaignBlocked):r.ledger(db,other,charge)
        with self.assertRaises(m.CampaignBlocked):t.budget_reservation(LIMIT,1)
    def test_unsettled_intent(self):
        self.go()
        alt=self.cap.directory/'copy'
        rows=m.CampaignJournal(self.cap.directory/'D1').read()
        j=m.CampaignJournal(alt/'D1',create_identity=rows[0]['payload']['identity'])
        for e in rows[1:]:
            j.append(e['event_type'],e['payload'])
            if e['event_type']=='dispatch_intent':break
        self.cap=replace(self.cap,directory=alt)
        self.calls.clear()
        with self.assertRaises(m.UncertainDispatch):self.go()
        self.assertFalse(self.calls)
if __name__=='__main__':unittest.main(verbosity=2)
