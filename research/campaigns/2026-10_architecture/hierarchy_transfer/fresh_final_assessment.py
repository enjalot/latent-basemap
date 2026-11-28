"""Frozen final assessment: report arithmetic, geometric witnesses and full costs.

The assessment is referenced by the joint opening contract. It cannot nominate
recipes or change margins. Numerical fitting/placement/report engines stay
unchanged. Every comparison, including failures and unknown costs, is retained.
"""
import argparse
import math
import os
from pathlib import Path
import time
import numpy as np
from threadpoolctl import threadpool_limits
from common import H, read, write, sha, now, guard
from fresh_validation_math import Workflow, key, subset_truth
from fresh_wide_math import WideWorkflow
from fresh_incumbent_math import Strong
from fresh_decision_rules import validate as validate_rule, decide
from fresh_report_verification import verify
from fresh_lifecycle_costs import resolve, dependency_labels, resolve_metric, COMPONENTS, RUNTIME_METRICS
from fresh_retained_candidates import scalar_oracle

CODE = ['fresh_final_assessment.py', 'fresh_lifecycle_costs.py', 'fresh_report_verification.py',
        'fresh_decision_rules.py', 'fresh_retained_candidates.py', 'run_fresh_checked.py']
TRUTH = ['truth-indptr.i64.npy', 'truth-indices.i32.npy', 'truth-weights.f64.npy']


def checked_stage(w, root, intent_sha):
    root = Path(root); w.bind(root/'terminal.json'); terminal = read(root/'terminal.json')
    assert terminal['status'] == 'complete' and terminal['returncode'] == 0 and terminal['worker_exited']
    w.bind(root/'summary.json', terminal['summary_sha256']); summary = read(root/'summary.json')
    assert summary['mode'] == 'fresh' and summary['intent_sha256'] == intent_sha
    w.bind(root/'bindings.json', summary['bindings_sha256'])
    for p,digest in read(root/'bindings.json').items(): w.bind(p,digest)
    for p,digest in summary.get('files', {}).items(): w.bind(root/p,digest)
    return summary


def recipe_groups(w):
    wide = w.contract['wide_reference_comparison']; cp = Path(wide['catalog']['path'])
    w.bind(cp,wide['catalog']['sha256']); catalog = read(cp)
    available = {r['recipe_key']:r for r in catalog['recipes']}
    retained = [r for r in w.recipes if r['name']=='openalex'] + [
        {'name':'openalex','dimension':d,'label':'retained_incumbent','kind':'retained_incumbent'} for d in [2,3]]
    return {'main':w.recipes,'wide':[available[k] for k in wide['recipe_keys']], 'retained':retained}


def validate_design(w, assessment, require_qualification=True):
    assert w.mode == 'fresh'
    assert assessment['status'] == 'frozen_final_assessment_before_fresh_outcomes'
    assert assessment['main_intent_name'] == w.intent_path.name
    assert set(assessment['blocks']) == {'main','wide','retained'}
    positions = assessment['score_witness_positions']
    assert positions == np.linspace(0,2047,32).astype(int).tolist()
    for f in CODE:
        assert assessment['implementation_bindings'][f] == sha(Path(__file__).parent/f)
        w.bind(Path(__file__).parent/f,assessment['implementation_bindings'][f])
    if require_qualification:
        proof = assessment['implementation_qualification']; root = Path(proof['path'])
        w.bind(root/'summary.json',proof['summary_sha256']); t=read(root/'terminal.json')
        assert t['status']=='complete' and t['summary_sha256']==proof['summary_sha256']
        summary=read(root/'summary.json'); assert not summary['fresh_queries_opened']
        assert summary['final_assessment_qualified_code'] == assessment['implementation_bindings']
    groups=recipe_groups(w)
    contracts={'main':w.contract,'wide':w.contract['wide_reference_comparison'],
               'retained':w.contract['incumbent_comparison']}
    counts={}
    for kind,recipes in groups.items():
        block=assessment['blocks'][kind]; contract=contracts[kind]
        cost_artifacts={(v['path'],v['sha256']) for v in contract['cost_basis']['artifacts']}
        assert cost_artifacts
        assert block['report_stage'] and Path(block['report_stage']).name == block['report_stage']
        cases={f"{r['name']}-{r['dimension']}d" for r in recipes}
        assert set(block['rules']) == set(block['costs']) == set(contract['contrasts']) == cases
        assert contract['decision_rule'] == {'assessment_block':kind,'schema':'quality_cohort_transition_cost_v1'}
        for case in sorted(cases):
            selected=[r for r in recipes if f"{r['name']}-{r['dimension']}d"==case]
            labels={r['label'] for r in selected}; assert set(block['costs'][case])==labels
            columns=contract['contrasts'][case]; candidates={c['candidate'] for c in columns}
            rules=block['rules'][case]; assert len(rules)==len(candidates)
            assert {r['candidate'] for r in rules}==candidates
            nref={'main':262144,'wide':1048576,'retained':217782}[kind]
            for rule in rules:
                validate_rule(rule); assert rule['references']==nref
                assert case==f"{rule['name']}-{rule['dimension']}d"
                assert set(rule['cohort_guard']['axes'])==set(contract['cohorts']['axes_by_representation'][rule['name']])
                assert set(rule['controls'])<=labels
                expected={(c['control'],c['budget']):c['minimum_delta'] for c in columns if c['candidate']==rule['candidate']}
                actual={(c['control'],c['budget']):c['minimum_delta'] for c in rule['contrasts']}
                assert actual==expected and len(actual)==sum(c['candidate']==rule['candidate'] for c in columns)
                assert set(rule['cost_limits']) <= set(block['costs'][case][rule['candidate']]['metrics'])|RUNTIME_METRICS
            # Cost placement dependencies use main descriptors, also for wide maps.
            cost_recipes=[r for r in w.recipes if f"{r['name']}-{r['dimension']}d"==case]
            if kind=='retained': cost_recipes += [r for r in selected if r['kind']=='retained_incumbent']
            for label,spec in block['costs'][case].items():
                dependency_labels(cost_recipes,label)
                assert set(dependency_labels(cost_recipes,label,'scoring'))<=labels
                assert set(spec['components'])==COMPONENTS and spec['scope'] and spec['metrics']
                assert not (set(spec['metrics']) & RUNTIME_METRICS)
                for metric in spec['metrics'].values():
                    if metric['kind']!='unknown':
                        item=metric['artifact'];assert (item['path'],item['sha256']) in cost_artifacts
                    resolve_metric(w,metric)
                for component,c in spec['components'].items():
                    assert c['scope']
                    if component=='query_placement': assert c['runtime']=='unique_main_evaluation_dependencies'
                    else:
                        assert c['artifacts'] and (c.get('measured_metrics') or c.get('unmeasured_reason'))
                        assert set(c.get('measured_metrics',[]))<=set(spec['metrics'])
                        for item in c['artifacts']:
                            assert (item['path'],item['sha256']) in cost_artifacts
                            w.bind(item['path'],item['sha256'])
        counts[kind]={'cases':len(cases),'recipes':len(recipes),'candidates':sum(len(v) for v in block['rules'].values())}
    return counts


def opening_check(main_intent_name):
    """Called before a fresh source engine and again by the final consumer."""
    w=Workflow(main_intent_name); assert w.mode=='fresh'
    descriptor=w.contract['final_assessment']; w.bind(descriptor['path'],descriptor['sha256'])
    path=Path(descriptor['path']); assert path.parent==H
    assessment=read(path); counts=validate_design(w,assessment)
    return w,assessment,{'status':'passed','utc':now(),'assessment':descriptor,
        'main_intent_sha256':w.intent_sha,'coverage':counts,'reserved_vectors_read_by_this_check':False}


def source_gate(w, root, summary, descriptor):
    path=Path(root)/'final-assessment-design-check.json'
    w.bind(path,summary['final_assessment_check_sha256']); check=read(path)
    assert check['status']=='passed' and check['assessment']==descriptor
    assert check['main_intent_sha256']==w.intent_sha
    assert check['engine_intent_sha256']==summary['intent_sha256']
    w.bind(Path(__file__).parent/(check['engine']+'.py'),check['engine_sha256'])
    assert check['reserved_vectors_read_by_this_check'] is False
    p=Path(root)/'opening-gate.json'; w.bind(p); assert check['utc']<=read(p)['utc']


def geometric_witnesses(arrays, geometry, truth, positions, budgets):
    positions=np.asarray(positions,np.int32); selected_truth=subset_truth(*truth,positions)
    results={}; visiting=set(); checks=[]
    def score(label):
        if label in results: return results[label]
        assert label not in visiting; visiting.add(label); g=geometry[label]
        reference=np.asarray(g['reference']); points=np.asarray(g['queries'])
        assert len(points)==len(arrays[label])
        if g['kind'] in ['static','retained_incumbent']:
            values=scalar_oracle(reference,points[positions],selected_truth,budgets)
        else:
            assert g['kind']=='fine_parent_policy'
            fine=scalar_oracle(reference,points[positions],selected_truth,[15,250],
                routes=(g['reference_route'],np.asarray(g['query_route'])[positions]))
            values=np.empty((len(positions),len(budgets)))
            for j,budget in enumerate(budgets):
                level=g['policy'][str(budget)]
                if level=='exclusive_fine': values[:,j]=fine[:,[15,250].index(budget)]
                else:
                    values[:,j]=score(level)[:,j]
                    np.testing.assert_array_equal(arrays[label][:,j],arrays[level][:,j])
        np.testing.assert_allclose(values,arrays[label][positions],atol=1e-13,rtol=0)
        checks.append({'label':label,'witnesses':positions.tolist(),'scalar_score_cells':int(values.size),
            'maximum_error':float(np.max(np.abs(values-arrays[label][positions]))),
            'scope':'Full-distance FP64 weighted tie credit; routed views keep global source15 denominator.'})
        visiting.remove(label); results[label]=values; return values
    assert set(geometry)==set(arrays)
    for label in arrays: guard(); score(label)
    return checks


def assess_case(reader, record, arrays, axes, families, samples, expected,
                geometry, truth, positions, recipes, receipts, placement_receipts, rules, cost_specs):
    arithmetic=verify(record,arrays,axes,families,samples,expected,receipts)
    ip,ids,mass=truth
    assert len(ip)==record['queries']+1 and ip[0]==0 and ip[-1]==len(ids)==len(mass)
    assert np.all(np.diff(ip)>0) and np.isfinite(mass).all() and np.all((mass>0)&(mass<=1))
    assert ids.min()>=0 and ids.max()<record['references']
    for q in range(record['queries']):
        lo,hi=ip[q:q+2]; assert len(np.unique(ids[lo:hi]))==hi-lo
        assert abs(math.fsum(float(v) for v in mass[lo:hi])-15)<1e-12
    assert all(len(g['reference'])==record['references'] for g in geometry.values())
    geometric=geometric_witnesses(arrays,geometry,truth,positions,record['budgets'])
    costs={label:resolve(reader,cost_specs[label],recipes,label,placement_receipts,receipts) for label in arrays}
    assert {r['candidate'] for r in rules}=={c['candidate'] for c in record['contrasts']}
    decisions=[decide(record,rule,costs[rule['candidate']]['metrics']) for rule in rules]
    return {'status':'complete','name':record['name'],'dimension':record['dimension'],
        'references':record['references'],'queries':record['queries'],
        'arithmetic_audit':arithmetic,'geometric_score_checks':geometric,'lifecycle_costs':costs,
        'decisions':decisions,'automatic_production_promotion':False,
        'scope':'Every frozen candidate and control is retained. Conditional intervals are separate by case/reference family. Descriptive cohort and transition requirements do not establish continuous zoom coherence. Unknown costs and small cohorts remain explicit limitations.'}


def run(assessment_name):
    tick=time.monotonic(); out=Path(os.environ['TRANSFER_OUT']); path=H/assessment_name
    specification=read(path); w,a,gate=opening_check(specification['main_intent_name'])
    assert a==specification and w.contract['final_assessment']=={'path':str(path),'sha256':sha(path)}
    write(out/'intent.json',a);write(out/'opening-check.json',gate)
    wide=WideWorkflow(a['blocks']['wide']['intent_name']); retained=Strong(a['blocks']['retained']['intent_name'])
    assert wide.main.intent_sha==w.intent_sha==retained.w.intent_sha
    groups=recipe_groups(w); records=[]
    main_eval=H/w.intent['evaluation_stage']; checked_stage(w,main_eval,w.intent_sha)
    native,nr=retained.upstream('native'); local,_=retained.upstream('local'); conditional,_=retained.upstream('conditional')
    retained_source,rs=retained.upstream('source'); assert rs['source_rebuild_qualified']
    source_gate(w,native,nr,w.contract['final_assessment'])
    source_gate(w,retained_source,rs,w.contract['final_assessment'])
    refs=retained.old_array(H/'incumbent-roles-v2/openalex','original-reference-positions.i32.npy')
    for kind,recipes in groups.items():
        guard(); block=a['blocks'][kind]
        owner={'main':w,'wide':wide,'retained':retained}[kind]
        intent=owner.intent; intent_sha=owner.intent_sha
        contract={'main':w.contract,'wide':wide.contract,'retained':retained.block}[kind]
        source=H/(w.intent['source_stage'] if kind=='retained' else intent['source_stage'])
        evaluation=H/intent['evaluation_stage']; report=H/block['report_stage']
        checked_stage(w,evaluation,intent_sha); summary=checked_stage(w,report,intent_sha)
        source_sha=w.intent_sha if kind=='retained' else intent_sha
        source_summary=checked_stage(w,source,source_sha)
        source_gate(w,source,source_summary,w.contract['final_assessment'])
        cases=sorted({(r['name'],r['dimension']) for r in recipes})
        assert {(r.get('name','openalex'),r['dimension']) for r in summary['cases']}==set(cases)
        for name,d in cases:
            guard(); case=f'{name}-{d}d'; chosen=[r for r in recipes if (r['name'],r['dimension'])==(name,d)]
            root=report/case; record=w.receipt(root)
            binding=next(r['receipt_sha256'] for r in summary['cases'] if (r.get('name','openalex'),r['dimension'])==(name,d))
            w.bind(root/'complete.json',binding); assert record['mode']=='fresh'
            assert record['decision_rule']==contract['decision_rule'] and record['scope_limits']==contract['scope_limits']
            arrays={r['label']:w.local_array(evaluation/case/r['label'],'recall.f64.npy') for r in chosen}
            receipts={label:w.receipt(evaluation/case/label) for label in arrays}
            cost_recipes=[r for r in w.recipes if (r['name'],r['dimension'])==(name,d)]
            placement={r['label']:w.receipt(main_eval/case/r['label']) for r in cost_recipes}
            if kind=='retained':
                cost_recipes += [r for r in chosen if r['kind']=='retained_incumbent']
                placement['retained_incumbent']=receipts['retained_incumbent']
            qroot=source/name; qr=w.receipt(qroot);w.bind(qroot/'labels.json',qr['files']['labels.json'])
            axes=read(qroot/'labels.json'); axes['boundary']=np.where(w.local_array(qroot,f'boundary-{d}d.bool.npy'),'boundary','interior').tolist()
            families=w.local_array(qroot,'query-family.npy')
            truth=(tuple(retained.old_array(native,f,True) for f in TRUTH) if kind=='retained'
                   else tuple(w.local_array(qroot,f) for f in TRUTH))
            if kind=='retained': np.testing.assert_array_equal(families,retained.old_array(native,'query-family.npy',True))
            geometry={}
            for recipe in chosen:
                label=recipe['label']
                if recipe['kind']=='retained_incumbent':
                    old=Path(retained.catalog['controls'][str(d)])
                    reference=retained.old_array(old.parent,old.name,True)[:217782]
                    points=retained.old_array(local if d==2 else conditional,'selected085-2d.f32.npy' if d==2 else 'selected-3d.f32.npy',True)
                else:
                    old=w.array(recipe['reference_and_development_coordinates'])
                    reference=old[refs] if kind=='retained' else old[slice(*recipe['reference_slice'])]
                    points=w.local_array(main_eval/case/label,'query-coordinates.f32.npy')
                g={'kind':recipe['kind'],'reference':reference,'queries':points}
                if recipe['kind']=='fine_parent_policy':
                    route=w.array(recipe['reference_and_development_route'])
                    g.update(reference_route=route[refs] if kind=='retained' else route[slice(*recipe['reference_slice'])],
                        query_route=w.local_array(main_eval/case/label,'route.u8.npy'),policy=recipe['policy'])
                geometry[label]=g
            nref={'main':262144,'wide':1048576,'retained':217782}[kind]
            budgets=[15,250,2000,16000]+([64000] if kind=='wide' else [])
            expected={'name':name,'dimension':d,'references':nref,'queries':2048,'budgets':budgets,
                'contrasts':contract['contrasts'][case],'inference':contract['inference']}
            result=assess_case(w,record,arrays,axes,families,w.local_array(root,'paired-bootstrap-delta.f64.npy'),expected,
                geometry,truth,a['score_witness_positions'],cost_recipes,receipts,placement,block['rules'][case],block['costs'][case])
            folder=out/kind/case;folder.mkdir(parents=True);write(folder/'complete.json',result)
            records.append({'block':kind,'case':case,'receipt_sha256':sha(folder/'complete.json'),
                'decisions':[{'candidate':r['candidate'],'status':r['status']} for r in result['decisions']]})
            write(out/'progress.json',{'status':'frozen_final_assessment','utc':now(),'complete_cases':len(records)})
    for reader in [wide,retained.w]:
        for p,digest in reader.bindings.items(): w.bind(p,digest)
    write(out/'bindings.json',w.bindings)
    write(out/'summary.json',{'status':'complete','utc':now(),'seconds':time.monotonic()-tick,
        'assessment_sha256':sha(path),'main_intent_sha256':w.intent_sha,'opening_contract':w.intent['opening_contract'],
        'cases':records,'bindings_sha256':sha(out/'bindings.json'),'verified_bindings':len(w.bindings),
        'fresh_queries_opened':True,'automatic_production_promotion':False,
        'scope':'Joint frozen assessment with separate conditional inference families. All candidates, failures, unknown costs and cohort gaps remain in the per-case records. Final scientific synthesis and owned-job/lease closure are separate deliverables.'})


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assessment-name',required=True)
    with threadpool_limits(limits=2): run(p.parse_args().assessment_name)
