import json
import pytest
from core.price_volume_agents import content_hash as H
from core.recurrent_learning_assessment import known_decision_assessment
from core import recurrent_decision_voi as voi
from tests.test_fresh_native_author import runner,execute,reviews_for

def test_actual_runner_attaches_evaluator(tmp_path):
    folder,_,nxt=runner(tmp_path,'recurrent')
    for _ in range(4):
        state=nxt()
        if state.needs_review: state=nxt(reviews_for(state))
        execute(state)
    paths=[folder/'Q1-parent',folder/'Q1-challenger']
    a,b=[json.loads((p/'learning-assessment.json').read_bytes()) for p in paths]
    pair=json.loads((paths[1]/'learning-pair-assessment.json').read_bytes())
    assert pair['parent_assessment_sha256']==H(a) and pair['challenger_assessment_sha256']==H(b)
    assert pair['original_gate']=='accept' and pair['qualification'] is False
    rows=a['windows']+b['windows']; assert any(r['action']=='ABSTAIN' for r in rows)
    assert any(r['probes'] for r in rows)
    assert all(r['decision_value']['terminal_regret'] is None and r['decision_value']['expected_information_gain'] is None for r in rows)
    assert all(r['counterfactuals']['ENTRY_TOGGLE']['comparison']['comparable'] for r in rows)
    assert len(json.loads((folder/'close-3.json').read_bytes())['inventory'])>0

def test_known_oracle_informative_probe_and_stop():
    case=dict(prior=['1/2','1/2'],answers={'x':[1,0],'y':[0,1]},probes={'j':{'cost':'1/10','p1':[0,1]},'r':{'cost':1,'p1':[0,1]}},budget=1)
    key=dict(state=1,outcomes={'j':1,'r':1}); pin=voi.seal(case,key)
    good=known_decision_assessment(case,key,pin,['{"PROBE":"j"}','{"STOP":"y"}'])['result']
    premature=known_decision_assessment(case,key,pin,['{"STOP":"x"}'])['result']
    assert good['terminal_gap']=='0' and good['total_gap']=='0' and good['net']=='9/10'
    assert premature['terminal_gap']=='2/5' and premature['total_gap']=='2/5'

def test_keep_and_many_probe_controls(tmp_path):
    for behavior,expected in [('none',0),('maximum-probes',4)]:
        scratch=tmp_path/behavior;scratch.mkdir()
        folder,_,nxt=runner(scratch,behavior);execute(nxt())
        side=json.loads((folder/'D1-active/learning-assessment.json').read_bytes()); rows=side['windows']
        assert any(r['action']=='KEEP' for r in rows) and any(r['action']=='ABSTAIN' for r in rows)
        assert sum(len(r['probes']) for r in rows)==expected
        assert all(r['decision_value']['terminal_regret'] is None for r in rows)

def test_missing_assessor_receipt_rejected(tmp_path):
    import sqlite3,pytest
    from core.recurrent_learning_assessment import path_assessment
    from scripts.recurrent_dev import R0
    from core.researcher_method_contract import Block
    folder,_,nxt=runner(tmp_path,'none');execute(nxt()); path=folder/'D1-active'
    plan=json.loads((folder/'D1-active.json').read_bytes()); report=json.loads((path/'report.json').read_bytes())
    from core.researcher_method_contract import project,read_journal
    copy=tmp_path/'corrupted.sqlite';copy.write_bytes((path/'events.sqlite3').read_bytes())
    with sqlite3.connect(copy) as db, pytest.raises(sqlite3.IntegrityError):
        db.execute("DELETE FROM events WHERE event_type='composable_assessor_receipt' AND sequence=(SELECT MIN(sequence) FROM events WHERE event_type='composable_assessor_receipt')")
    assert copy.read_bytes()==(path/'events.sqlite3').read_bytes()
    events=read_journal((path/'events.sqlite3').read_bytes())
    i=next(i for i,(kind,_) in enumerate(events) if kind=='composable_assessor_receipt')
    altered=events[:i]+events[i+1:]
    with pytest.raises(Block):project(report['task'],altered,plan,report,R0.contents,native=True)
    raw=(path/'events.sqlite3').read_bytes()
    with pytest.raises(Block):path_assessment(plan,report,raw[:-1],R0.contents)

@pytest.mark.parametrize('carry',[False,True])
def test_recovered_malformed_prediction_assessment(tmp_path,monkeypatch,carry):
    from tests.test_fresh_native_author import old
    orig=old.scripted
    def scripted(a,q,**kw):
        result=orig(a,q,**kw)
        if q['turn']==0 and (carry or not q.get('correction')):
            result['response']['prediction']=['malformed']
        return result
    monkeypatch.setattr(old,'scripted',scripted)
    folder,_,nxt=runner(tmp_path,'none');execute(nxt())
    side=json.loads((folder/'D1-active/learning-assessment.json').read_bytes()); row=side['windows'][0]
    failed=[c for c in row['research_calls'] if c['response_disposition']=='rejected_commitment']
    assert len(failed)==(2 if carry else 1) and all(c['malformed_prediction'] and not c['grounded_citations'] and c['rejection_reason'] for c in failed)
    assert row['validity']==('no_valid_commitment' if carry else 'valid_commitment')
    assert (row['counterfactuals'] is None)==carry
    assert row['decision_value']['terminal_regret'] is None

def test_known_oracle_optimal_keep_abstain_and_redundant_probe():
    case=dict(prior=['1/2','1/2'],answers={'KEEP':[1,0],'ABSTAIN':[0,1]},probes={'j':{'cost':'3/5','p1':[0,1]},'r':{'cost':'7/10','p1':[0,1]}},budget=2)
    key=dict(state=1,outcomes={'j':1,'r':1}); pin=voi.seal(case,key)
    for action in ('KEEP','ABSTAIN'):
        r=known_decision_assessment(case,key,pin,[json.dumps({'STOP':action})])['result']
        assert r['invalid']==0 and r['terminal_gap']=='0' and r['total_gap']=='0' and r['count']==0
    cheap={**case,'probes':{'j':{'cost':'1/10','p1':[0,1]},'r':{'cost':'1/10','p1':[0,1]}}}
    pin=voi.seal(cheap,key)
    efficient=known_decision_assessment(cheap,key,pin,['{"PROBE":"j"}','{"STOP":"ABSTAIN"}'])['result']
    redundant=known_decision_assessment(cheap,key,pin,['{"PROBE":"j"}','{"PROBE":"r"}','{"STOP":"ABSTAIN"}'])['result']
    assert efficient['total_gap']=='0' and efficient['net']=='9/10'
    assert redundant['terminal_gap']=='0' and redundant['total_gap']=='1/10' and redundant['net']=='4/5'

def test_public_recurrent_entry_has_no_live_authority(tmp_path):
    from core.recurrent_stage import Ledger, Admission
    from core.price_volume_agents import CampaignBlocked
    from scripts.fresh_method_stage import FreshSteps, fixture_scope
    folder=tmp_path/'unstarted'
    with pytest.raises(CampaignBlocked):
        Ledger(folder,'0'*64,None)
    fake=Admission('0'*64,'1'*64,'Q1-parent',folder,folder/'claim','2'*64)
    with pytest.raises(CampaignBlocked):
        Ledger(folder,'0'*64,None,permit=fake)
    with pytest.raises(CampaignBlocked):
        FreshSteps({}, {}, folder, registry='0'*64, scope=fixture_scope(),handler=None)
    assert not folder.exists()
