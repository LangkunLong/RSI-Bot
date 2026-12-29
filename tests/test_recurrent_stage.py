import unittest,json,httpx,tempfile
from tests import dev_fixture as old
from tests.dev_fixture import pd,research_prefix_digest
from pathlib import Path
from scripts.recurrent_dev import TASKS,c,Run,n,H,m,R0,ResearcherArtifact,compare
def world(i):
    if TASKS[i].startswith("D"): return old.world(i)
    days = tuple(d.date().isoformat() for d in pd.bdate_range(f'{2010+2*i}-01-04', periods=228))
    def reveal(end):
        sessions = days[:days.index(end)+1]
        rows = []
        names = ('AAA','BBB','CCC','DDD','EEE')
        for t,day in enumerate(sessions):
            for symbol,signal in zip(names,(200,215,217,217,223),strict=False):
                price = 30 if t<signal else 34 if t<=signal+1 else 26-i
                if symbol=='AAA' and t>=211: price=29
                if symbol in ('CCC','DDD') and signal<t<221: price=34
                if symbol=='BBB' and t>signal:
                    price = 34
                rows.append(dict(date=day,ticker=symbol,open=price-.05,high=price+.2,low=price-.25,
                                 close=float(price),volume={'CCC':1600.,'DDD':1350.}.get(symbol,2300.) if t==signal else 1000.,bar_valid=True))
            price=100+t*.1
            rows.append(dict(date=day,ticker='SPY',open=price-.05,high=price+.2,low=price-.25,
                             close=price,volume=1000.,bar_valid=True))
        return dict(sessions=sessions,bars=pd.DataFrame(rows),identity_map=[],input_hashes={},
                    membership=pd.DataFrame([dict(effective_date=days[0],ticker=s,member=1) for s in names]),
                    metadata=dict(data_cutoff=end,non_tradable_reference_symbols=('IWM','QQQ','SPY')),
                    coverage_warnings=dict(invalid_ohlcv_rows=0,zero_volume_rows=0))
    windows=tuple(c.Window(days[t:t+n],research_prefix_digest(reveal(days[t+n-1]),days[t+n-1]))
                  for t,n in ((200,16),(216,6),(222,6)))
    return days[:200],windows,reveal

class Integration(unittest.TestCase):
    def setUp(self):
        d=tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.folder=Path(d.name)/'root'
        self.n=0
        self.mode='normal'
        worlds={k:world(i) for i,k in enumerate(TASKS)}
        self.r=Run({k:v[:2] for k,v in worlds.items()},{k:v[2] for k,v in worlds.items()},self.folder,self.mock)
    def mock(self,req):
        if req.method=='GET':
            route=dict(tag='kt/mxfp4',name='KT | '+n.APPROVAL['model_snapshot'],provider_name='KT',
                supported_parameters=['max_tokens','response_format','structured_outputs','reasoning'],
                context_length=1048576,max_completion_tokens=2048,pricing={'prompt':'0.00000035','completion':'0.000009'})
            return httpx.Response(200,json={'data':dict(id=n.APPROVAL['model'],endpoints=[route])})
        self.n+=1
        msg=json.loads(req.content)['messages']
        obj=json.loads(msg[1]['content'])
        q,a=obj['request'],obj['agent']
        if q['phase']=='self_revision':
            assert 'prior_verdict' not in msg[0]['content']
            g=q['generation']
            assert all(x.startswith(f'D{g}:') for x in q['evidence_ids'])
            raw=dict(instruction=a['instruction'],research_notes='synthetic'+str(g),
                evidence_ids=q['evidence_ids'],parent_agent_hash=H(a),rationale='Development evidence.')
            if self.mode=='skip':
                if g==1:raw['parent_agent_hash']='forged'
                else:raw['research_notes']=a['research_notes']
        else:
            raw=old.scripted(old.ROOT.agent,q)['response']
            if q['settled_account']['end'][:4] in ('2010','2014'): pass
            elif q['turn']:
                raw['decision']=dict(action='ABSTAIN',policy_hash=None)
                raw['prediction']['direction']='decrease'
                if self.mode=='noop':raw['prediction']['minimum_effect']=0
            elif self.mode=='noop':
                raw['decision']=dict(action='ABSTAIN',policy_hash=None)
            elif not q['probes']:
                raw['decision']=dict(action='PROBE',parent_policy_hash=q['incumbent_policy_hash'],
                    changes={'volume_multiplier':1.25 if a['research_notes']=='synthetic1' else 1.75},decision_impact='Test eligibility.')
            else:
                probe=q['probes'][0]
                assert probe['eligible']
                raw['decision']=dict(action='ADOPT',policy_hash=probe['policy_hash'])
        payload=dict(id='mock'+str(self.n),model=n.APPROVAL['model' if self.n%2 else 'model_snapshot'],provider='KT',
            usage=dict(prompt_tokens=100,completion_tokens=100,cost=.000935),
            choices=[dict(finish_reason='stop',message=dict(content=json.dumps(raw)))])
        if self.mode=='duplicate':payload['id']='same'
        if self.mode=='billing':return httpx.Response(200,content=b'{"id":"duplicate",'+json.dumps(payload).encode()[1:])
        return httpx.Response(200,json=payload)
    def test_normal(self):
        s=self.r.run()
        print(s)
        import shutil
        if Path('../capture.flag').exists():
            shutil.copytree(self.folder,Path('../synthetic'))
        self.assertEqual([x['decision'] for x in s['gates']],['accept','retain'])
        self.assertTrue(s['audit'])
        self.assertEqual(self.n,s['calls'])
    def test_skip(self):
        self.mode='skip'
        s=self.r.run()
        self.assertEqual([x['decision'] for x in s['gates']],['skip','skip'])
        self.assertFalse(s['audit'])
    def test_noop(self):
        self.mode='noop'
        s=self.r.run()
        self.assertEqual([x['decision'] for x in s['gates']],['incomparable']*2)
    def test_billing(self):
        self.mode='billing'
        with self.assertRaises(m.CampaignBlocked):self.r.run()
        with self.assertRaises(m.CampaignBlocked):self.r.l.ready('D2-active',6)
        self.assertEqual(self.n,1)
    def test_unsigned(self):
        with self.assertRaises(m.CampaignBlocked):Run({}, {}, self.folder)
    def test_forged(self):
        (self.folder/'scratch').mkdir()
        self.r.path('D1','active',R0)
        with self.assertRaises(m.CampaignBlocked):self.r.evidence('Q1')
        (self.folder/'D1-active/report.json').write_text('{}')
        with self.assertRaises(m.CampaignBlocked):self.r.author('D1')
    def test_duplicate_charge(self):
        self.mode='duplicate'
        with self.assertRaises(m.CampaignBlocked):self.r.run()
        with self.assertRaises(m.CampaignBlocked):self.r.l.ready('D2-active',6)
        self.assertEqual(self.n,2)
    def test_exhaustion(self):
        l=self.r.l
        for i in range(50):
            with l.transaction() as db:
                db.execute('INSERT INTO calls VALUES(?,?,?,?,?,?,?)',(str(i),str(i),str(i),'x',str(i),'x','0'))
            l.count+=1
        with self.assertRaises(m.CampaignBlocked):l.ready('D2-active',6)
        self.assertEqual(self.n,0)
    def test_context(self):
        (self.folder/'scratch').mkdir()
        self.r.path('D1','active',R0)
        self.r.active=ResearcherArtifact.from_agent(old.ROOT.agent)
        with self.assertRaises(m.CampaignBlocked):self.r.author('D1')
    def test_semantics(self):
        from copy import deepcopy
        left=dict(task='Q1',world='x',opening='y',errors=[0,0,0],rows=[
            dict(semantics=['max_drawdown','decrease',.001],verdict='rejected') for _ in range(2)])
        for i,value in enumerate(['cagr','increase',.002]):
            right=deepcopy(left)
            right['rows'][0]['verdict']='supported'
            right['rows'][1]['semantics'][i]=value
            self.assertEqual(compare(left,right),'incomparable')
    def test_stale_root(self):
        (self.folder/'root.json').write_text('{}')
        with self.assertRaises(m.CampaignBlocked):self.r.run()
        self.assertEqual(self.n,0)
if __name__=='__main__':unittest.main(verbosity=2)
