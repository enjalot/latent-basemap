"""Pre-admit frozen 4M transfers behind the existing independent 1M query gates."""
from .common import *
from .stage_benchmarks import job
from .scheduler_phase_v3 import validate
import ast
from collections import Counter
import importlib
import inspect
import sys


FAMILIES={'motif':10,'flow':13}
QUAL=ROOT/'reports/window-extension-scale4m-adapters-qualification-v1.json'
ADMIT=ROOT/'registrations/window-extension-scale4m-admission-v1.json'


def modules(family):
    return tuple(importlib.import_module(MODULE+'.'+family+suffix) for suffix in
        ['_window_probe','_window_probe_4m','_window_evaluation','_window_evaluation_4m'])


def select(source,evaluation,gate):
    assert gate['status']=='complete' and source['reference_count']==1000000
    selected={}
    for row in gate['records']:
        if not row['four_million_transfer_gate']:continue
        item=evaluation['selections'][row['arm']]
        assert item['mode'] in source['modes']
        arm=item['source_arm'];assert arm not in selected
        assert evaluation['arms'][row['arm']]==source['arms'][arm]
        selected[arm]=source['arms'][arm]
    return selected


def dump(function):return ast.parse(inspect.getsource(function))


def qualify():
    source=dict(reference_count=1000000,modes=['flow'],arms=dict(b0005=.0005,b0010=.001))
    evaluation=dict(selections={a:dict(mode='flow',source_arm=a) for a in source['arms']},arms=source['arms'])
    gate=dict(status='complete',records=[dict(arm=a,four_million_transfer_gate=a=='b0010') for a in source['arms']])
    assert select(source,evaluation,gate)=={'b0010':.001}
    assert select(source,evaluation,dict(gate,records=[]))=={}
    changed=dict(evaluation,arms=dict(b0005=.0005,b0010=.002))
    try:select(source,changed,gate)
    except AssertionError:pass
    else:raise AssertionError('Changed source-loss budget accepted')
    proofs=[]
    for family,number in FAMILIES.items():
        old,new,oe,ne=modules(family)
        assert ast.dump(dump(old.worker))==ast.dump(dump(new.worker))
        tree=dump(new.run);changed=[]
        for node in ast.walk(tree):
            if isinstance(node,ast.Constant) and node.value==4000000:
                node.value=1000000;changed.append('population_assertion')
        assert changed==['population_assertion'] and ast.dump(tree)==ast.dump(dump(old.run))
        tree=dump(ne.materialize);counts=Counter()
        for node in ast.walk(tree):
            if isinstance(node,ast.Constant) and node.value==4000000:
                node.value=1000000;counts['population']+=1
            if isinstance(node,ast.BoolOp) and isinstance(node.op,ast.And) and ast.unparse(node.values[0])=="reg['selected_from_1m_only']":
                node.values[0]=ast.parse("decision['proxy_admission_passed']",mode='eval').body;counts['admission']+=1
        assert counts==dict(population=1,admission=1)
        assert ast.dump(tree)==ast.dump(dump(oe.materialize))
        tree=dump(ne.readout);renamed=Counter()
        for node in ast.walk(tree):
            if isinstance(node,ast.Constant) and isinstance(node.value,str):
                if f'round{number:02d}-{family}-4m-' in node.value:
                    node.value=node.value.replace(f'round{number:02d}-{family}-4m-',f'round{number:02d}-{family}-');renamed['paths']+=1
                if node.value=='four_million_replication_gate':
                    node.value='four_million_transfer_gate';renamed['gate_access']+=1
            if isinstance(node,ast.keyword) and node.arg=='four_million_replication_gate':
                node.arg='four_million_transfer_gate';renamed['gate_field']+=1
            if isinstance(node,ast.keyword) and node.arg=='replicated4m':
                node.arg='eligible4m';renamed['print_field']+=1
        assert renamed==dict(paths=2,gate_access=1,gate_field=1,print_field=1)
        assert ast.dump(tree)==ast.dump(dump(oe.readout))
        for function in ['score','tile']:
            assert ast.dump(dump(getattr(ne,function)))==ast.dump(dump(getattr(oe,function)))
        stage=inspect.getsource(ne.stage)
        assert "selected = list(probe['records'])" in stage and 'proxy_admission_passed' not in stage
        assert f'round{number:02d}-evaluation-producer-admission-4m-v1.json' in inspect.getsource(ne.admit)
        assert ne.PANEL=='projection-4000000'
        assert new.REG==ne.SOURCE_REG and new.OUT==ne.PROBE
        assert new.REG==ROOT/f'registrations/round{number:02d}-{family}-window-portfolio-4m-v1.json'
        assert ne.EVAL!=oe.EVAL and ne.OUT!=oe.OUT
        proofs.append(dict(family=family,source_worker_unchanged=True,
            source_run_only_population_assertion_changed=True,materializer_only_population_and_admission_changed=True,
            paired_readout_numeric_ast_unchanged=True,readout_metadata_renames=dict(renamed),
            all_1m_admitted_arms_retained_at4m=True,explicit4m_panel=True,
            old_probe=bind(old.__file__),probe=bind(new.__file__),old_evaluator=bind(oe.__file__),evaluator=bind(ne.__file__)))
    immutable(QUAL,dict(status='passed',proofs=proofs,selection_uses_1m_query_gate_only=True,
        budget_change_rejected=True,source=bind(Path(__file__)),completed_utc=now()))
    print('4M extension adapters qualified: worker, numerical materializer and paired readout preserved')


def admit():
    q=read(QUAL);assert q['status']=='passed' and q['source']==bind(Path(__file__))
    baseline=ROOT/'registrations/round07-source-portfolio-4m-v1.json';base=read(baseline)
    source=ROOT/'registrations/round06-pagerank-best-basis-4m-v1.json';prior=read(source)
    assert base['reference_count']==prior['reference_count']==4000000 and base['parent']==prior['parent']
    for b in [base['parent'],prior['graph'],*base['statistics'].values()]:assert bind(b['path'])==b
    graph=read(prior['graph']['path']);parent=read(base['parent']['path'])
    assert graph['neighbors_excluding_self']==90 and graph['all4m_parent_source15_replayed_bitwise']
    assert graph['partition']==parent['partition'] and not parent['query_interactions']
    records=[]
    for proof in q['proofs']:
        family=proof['family'];old,new,oe,ne=modules(family)
        for key in ['old_probe','probe','old_evaluator','evaluator']:assert bind(proof[key]['path'])==proof[key]
        records.append(dict(family=family,original_registration=bind(old.REG),
            original_evaluation=str(oe.EVAL),query_gate=str(oe.OUT),query_gate_exists_at_admission=oe.OUT.exists(),
            target_registration=str(new.REG),target_evaluation=str(ne.EVAL),target_readout=str(ne.OUT)))
    immutable(ADMIT,dict(status='admitted_pending_1m_query_gates',records=records,qualification=bind(QUAL),
        baseline_registration=bind(baseline),matched_source_registration=bind(source),
        baseline_probe=bind(base['output']),source=bind(Path(__file__)),
        policy='Only the existing1M independent-query gate admits each arm. Evaluate every admitted budget at4M even if its4M source-only gain is below1%; retain failed transfers. Same source-loss budgets,seed,512 original owners and matched90-neighbor proposal capacity. All three query predictors,six recall/FFR budgets,loading,coverage,source excess,density andtissue diagnostics remain; no automatic8M transfer.',
        protected_roles_opened=False,registered_utc=now()))
    for row in records:
        family=row['family'];identifier=f'r{FAMILIES[family]:02d}-{family}-4m-transfer-admission'
        job(identifier,[PYTHON,'-m',MODULE+'.window_extension_scale4m','stage',family],
            seconds=180,threads=1,memory=2,disk=.02,outputs=[row['target_registration']],
            dependencies=[ADMIT,QUAL,row['query_gate'],row['original_evaluation']],priority=33)
        validate(read(ROOT/'specs'/(identifier+'.job.json')),read(ROOT/'campaign.json'))
    print('Future 4M transfers wait for the two independent1M query gates')


def stage(family):
    admission=read(ADMIT);qualification=read(QUAL)
    assert admission['source']==qualification['source']==bind(Path(__file__))
    assert admission['qualification']==bind(QUAL)
    proof=next(r for r in qualification['proofs'] if r['family']==family)
    for key in ['old_probe','probe','old_evaluator','evaluator']:assert bind(proof[key]['path'])==proof[key]
    old,new,oe,ne=modules(family)
    entry=next(r for r in admission['records'] if r['family']==family)
    assert bind(old.REG)==entry['original_registration']
    original=read(old.REG);evaluation=read(oe.EVAL);gate=read(oe.OUT)
    assert gate['registration']==bind(oe.EVAL) and gate['original_registration']==bind(old.REG)
    assert gate['source_screen']==bind(old.OUT)
    selected=select(original,evaluation,gate)
    if not selected:
        immutable(new.REG,dict(status='closed_no_1m_query_arms',arms={},advancement_evidence=bind(oe.OUT),
            pre_admission=bind(ADMIT),source=bind(Path(__file__)),completed_utc=now()))
        immutable(ne.OUT,dict(status='complete',records=[],no_1m_query_arms_passed=True,
            no_4m_runs=True,advancement_evidence=bind(oe.OUT),pre_admission=bind(ADMIT),completed_utc=now()))
        print(family,'no 1M query arm qualifies for 4M');return
    for key in ['baseline_registration','matched_source_registration','baseline_probe']:
        b=admission[key];assert bind(b['path'])==b
    base=read(admission['baseline_registration']['path']);prior=read(admission['matched_source_registration']['path'])
    for arm in selected:assert arm in base['arms'] and base['arms'][arm]==selected[arm]
    parent=read(base['parent']['path']);assert parent['reference_count']==parent['fitted_rows']==4000000
    immutable(new.REG,dict(original,status='registered',parent=base['parent'],graph=prior['graph'],
        reference_count=4000000,arms=selected,work=str(ROOT/f'data/{family}-window-proposals/reference4m-v1'),
        baseline_registration=admission['baseline_registration'],baseline_statistics=base['statistics'],
        baseline_probe=admission['baseline_probe'],predecessor=bind(old.REG),advancement_evidence=bind(oe.OUT),
        source_evaluation=bind(oe.EVAL),selected_from_1m_only=True,adapter_qualification=bind(QUAL),
        pre_admission=bind(ADMIT),producer=bind(new.__file__),source=bind(Path(__file__)),
        scaling_condition='Four million reference-fitted projection rows under fixed corrected2M coarse support and512 original owners; separately labelled from canonical4M training-support benchmarks. Theheldout1M selection andprojection4M transfer are different reference populations,not a nested reference-density law.',
        transfer_policy=admission['policy'],registered_utc=now()))
    identifier=f'r{FAMILIES[family]:02d}-{family}-4m-source-probe'
    job(identifier,[PYTHON,'-m',MODULE+'.'+family+'_window_probe_4m'],fit=True,
        seconds=900,threads=4,memory=12,disk=1.2,outputs=[new.OUT],
        dependencies=[new.REG,QUAL,ADMIT],priority=38)
    validate(read(ROOT/'specs'/(identifier+'.job.json')),read(ROOT/'campaign.json'))
    ne.admit()
    print('Admitted4M',family,'arms',list(selected),'from1M independent-query gates only')


if __name__=='__main__':
    {'qualify':qualify,'admit':admit,'stage':stage}[sys.argv[1]](*sys.argv[2:])
