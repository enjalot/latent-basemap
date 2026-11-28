"""Qualify the final consumer using old16 queries and bounded metadata fixtures."""
import copy
import csv
import os
from pathlib import Path
import time
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
from threadpoolctl import threadpool_limits
from common import H, read, write, sha, now, guard
from audit_validation_preparation import Audit
from fresh_final_assessment import assess_case, validate_design, CODE
from fresh_lifecycle_costs import resolve_metric, resolve, dependency_labels, COMPONENTS, number
from fresh_validation_report import cohort_summary
from inference import bootstrap, intervals
from qualify_fresh_decisions import fixture_rule
import run_fresh_checked

INTENT='final-assessment-qualification-intent-v1.json'


def unknown_spec(artifact):
    components={name:{'scope':'Qualification fixture; no complete lifecycle cost estimate.',
        'artifacts':[artifact],'unmeasured_reason':'Deliberately unspecified in implementation fixture.'}
        for name in COMPONENTS if name!='query_placement'}
    components['query_placement']={'scope':'Actual old-query placement dependencies.',
                                  'runtime':'unique_main_evaluation_dependencies'}
    return {'scope':'Implementation fixture only; unknown phases never become zero.',
        'components':components,'metrics':{'fit_row_epochs':{'kind':'unknown','reason':'No candidate cost nomination in this fixture.',
            'unit':'training rows times epochs','scope':'Unknown fixture input.'}}}


def descriptor_array(a, descriptor):
    a.bind(descriptor['path'],descriptor['sha256'])
    if descriptor.get('receipt_path'): a.bind(descriptor['receipt_path'],descriptor['receipt_sha256'])
    return np.load(descriptor['path'],mmap_mode='r')


def summary_array(a, root, filename):
    root=Path(root);r=read(root/'summary.json');a.bind(root/'summary.json')
    a.bind(root/filename,r['files'][filename]);return np.load(root/filename,mmap_mode='r')


def fixture_report(name,d,nref,arrays,axes,receipts,control):
    budgets=[15,250,2000,16000]+([64000] if nref==1048576 else [])
    columns=[{'candidate':label,'control':control,'budget':b,'minimum_delta':0. if b==15 else -.005}
             for label in arrays if label!=control for b in budgets]
    delta=np.column_stack([arrays[c['candidate']][:,budgets.index(c['budget'])]-arrays[control][:,budgets.index(c['budget'])] for c in columns])
    samples,inference=bootstrap(delta,202610194026+nref+d);ci=intervals(samples,len(columns))
    contrasts=[]
    for i,c in enumerate(columns):
        j=budgets.index(c['budget']);v=delta[:,i]
        contrasts.append({**c,'candidate_mean':float(arrays[c['candidate']][:,j].mean()),
            'control_mean':float(arrays[control][:,j].mean()),'delta':float(v.mean()),
            'conditional_family_adjusted95_percentile_interval':ci[i].tolist(),
            'clears_frozen_conditional_margin':bool(ci[i,0]>=c['minimum_delta']),
            'gain_fraction':float(np.mean(v>1e-13)),'loss_fraction':float(np.mean(v < -1e-13)),
            'per_query_delta_quantiles':np.quantile(v,[0,.05,.5,.95,1]).tolist()})
    cost_fields=['placement_seconds','score_seconds','cost_scope']+(['reused_main_placement_seconds'] if nref==1048576 else [])
    record={'status':'complete','mode':'exposed16_assessment_fixture_not_scientific_inference',
        'name':name,'dimension':d,'references':nref,'queries':16,'budgets':budgets,
        'maps':{label:{'mean':v.mean(0).tolist(),'query_score_quantiles':np.quantile(v,[0,.05,.5,.95,1],axis=0).tolist()} for label,v in arrays.items()},
        'contrasts':contrasts,'cohorts':cohort_summary(axes,arrays,delta),
        'transitions':{label:r['transitions'] for label,r in receipts.items()},
        'query_only_cost':{label:{f:r[f] for f in cost_fields} for label,r in receipts.items()},
        'inference':{**inference,'metrics_in_family':len(columns),'family_confidence':.95}}
    expected={k:record[k] for k in ['name','dimension','references','queries','budgets']}
    expected.update(contrasts=columns,inference=inference)
    return record,samples,expected,[fixture_rule(record,label) for label in arrays if label!=control]


def real_cases(a,out):
    catroot,_=a.stage('fresh-validation-catalog-v4');catalog=read(catroot/'catalog.json')
    wideroot,_=a.stage('fresh-wide-catalog-v1');wide=read(wideroot/'catalog.json')
    artifact={'path':str(catroot/'catalog.json'),'sha256':sha(catroot/'catalog.json')}
    stages=['fresh-validation-expanded-canary-source-v1','fresh-validation-expanded-canary-evaluation-v1',
        'fresh-wide-canary-source-v1','fresh-wide-canary-evaluation-v1','fresh-incumbent-evaluation-canary-v1',
        'fresh-incumbent-native-canary-v1','fresh-incumbent-local-canary-v1','fresh-incumbent-conditional-canary-v1',
        'fresh-incumbent-catalog-v1']
    for stage in stages:a.stage(stage)
    labels=['small_whole250','large_coarse200','large_flat263long','mature_fine15'];results=[]
    retained_cat=read(H/'fresh-incumbent-catalog-v1/catalog.json')
    a.bind(H/'fresh-incumbent-catalog-v1/catalog.json')
    refs=a.array(H/'incumbent-roles-v2/openalex','original-reference-positions.i32.npy')
    main_eval=H/'fresh-validation-expanded-canary-evaluation-v1'
    for kind,nref in [('main',262144),('wide',1048576),('retained',217782)]:
        for d in [2,3]:
            guard();name='openalex';case=f'{name}-{d}d'
            selected=[r for r in (wide if kind=='wide' else catalog)['recipes'] if r['name']==name and r['dimension']==d and r['label'] in labels]
            selected.sort(key=lambda r:labels.index(r['label']));assert len(selected)==4
            cost_recipes=[r for r in catalog['recipes'] if r['name']==name and r['dimension']==d and r['label'] in labels]
            if kind=='retained':
                pseudo={'name':name,'dimension':d,'label':'retained_incumbent','kind':'retained_incumbent'}
                selected.append(pseudo);cost_recipes.append(pseudo)
            evaluation=H/{'main':'fresh-validation-expanded-canary-evaluation-v1','wide':'fresh-wide-canary-evaluation-v1','retained':'fresh-incumbent-evaluation-canary-v1'}[kind]
            source=H/('fresh-wide-canary-source-v1' if kind=='wide' else 'fresh-validation-expanded-canary-source-v1')/name
            arrays={r['label']:a.array(evaluation/case/r['label'],'recall.f64.npy') for r in selected}
            receipts={label:a.receipt(evaluation/case/label) for label in arrays}
            placement={label:a.receipt(main_eval/case/label) for label in labels}
            if kind=='retained':placement['retained_incumbent']=receipts['retained_incumbent']
            qr=a.receipt(source);a.bind(source/'labels.json',qr['files']['labels.json']);axes=read(source/'labels.json')
            axes['boundary']=np.where(a.array(source,f'boundary-{d}d.bool.npy'),'boundary','interior').tolist()
            families=a.array(source,'query-family.npy');assert len(families)==16
            native=H/'fresh-incumbent-native-canary-v1'
            truth=tuple(summary_array(a,native,f) if kind=='retained' else a.array(source,f)
                        for f in ['truth-indptr.i64.npy','truth-indices.i32.npy','truth-weights.f64.npy'])
            if kind=='retained':np.testing.assert_array_equal(families,summary_array(a,native,'query-family.npy'))
            geometry={}
            for r in selected:
                label=r['label']
                if label=='retained_incumbent':
                    old=Path(retained_cat['controls'][str(d)])
                    reference=summary_array(a,old.parent,old.name)[:nref]
                    folder=H/('fresh-incumbent-local-canary-v1' if d==2 else 'fresh-incumbent-conditional-canary-v1')
                    points=summary_array(a,folder,'selected085-2d.f32.npy' if d==2 else 'selected-3d.f32.npy')
                else:
                    old=descriptor_array(a,r['reference_and_development_coordinates'])
                    reference=old[refs] if kind=='retained' else old[slice(*r['reference_slice'])]
                    points=a.array(main_eval/case/label,'query-coordinates.f32.npy')
                g={'kind':r['kind'],'reference':reference,'queries':points}
                if r['kind']=='fine_parent_policy':
                    route=descriptor_array(a,r['reference_and_development_route'])
                    g.update(reference_route=route[refs] if kind=='retained' else route[slice(*r['reference_slice'])],
                        query_route=a.array(main_eval/case/label,'route.u8.npy'),policy=r['policy'])
                geometry[label]=g
            control='retained_incumbent' if kind=='retained' else 'large_flat263long'
            record,samples,expected,rules=fixture_report(name,d,nref,arrays,axes,receipts,control)
            costs={label:unknown_spec(artifact) for label in arrays}
            result=assess_case(a,record,arrays,axes,families,samples,expected,geometry,truth,np.arange(16),cost_recipes,receipts,placement,rules,costs)
            assert all(v['status']!='meets_assessed_frozen_requirements' for v in result['decisions'])
            result['fixture_only_not_nomination']=True
            folder=out/kind/case;folder.mkdir(parents=True);write(folder/'qualification.json',result)
            results.append({'scenario':kind,'case':case,'maps':len(arrays),'contrasts':len(record['contrasts']),
                'scalar_geometric_cells':sum(x['scalar_score_cells'] for x in result['geometric_score_checks']),
                'maximum_scalar_geometric_error':max(x['maximum_error'] for x in result['geometric_score_checks']),
                'decision_paths':len(rules),'qualification_sha256':sha(folder/'qualification.json')})
            if len(results)==1:
                damaged={k:{**v} for k,v in geometry.items()};damaged[control]['queries']=np.array(damaged[control]['queries'])+10000
                try:assess_case(a,record,arrays,axes,families,samples,expected,damaged,truth,np.arange(16),cost_recipes,receipts,placement,rules,costs)
                except AssertionError:pass
                else:raise AssertionError('Changed query coordinates escaped geometric audit')
    return results


def cost_checks(a):
    checked=0;unknown=0;template=None
    for stage in ['backbone-hierarchy-report-v1','backbone-static-blend-report-v1','mature-transfer-report-v1','policy-costs-retained-v1']:
        root,_=a.stage(stage);path=root/('costs.csv' if stage.startswith('policy-costs') else 'recipe-costs.csv')
        artifact={'path':str(path),'sha256':a.bind(path)}
        with path.open() as f:rows=list(csv.DictReader(f))
        label='policy' if stage.startswith('policy-costs') else 'arm'
        excluded={'study','representation','dimension','arm','group','policy','scope'}
        for row in rows:
            for column,value in row.items():
                if column in excluded:continue
                spec={'kind':'csv_cell','artifact':artifact,'where':{k:row[k] for k in ['representation','dimension',label]},
                    'column':column,'unit':'original CSV field units','scope':'Parser qualification; original scope retained.'}
                if template is None:template=copy.deepcopy(spec)
                resolved=resolve_metric(a,spec)
                assert resolved==(None if value=='' else float(value));checked+=1;unknown+=resolved is None
    cat=read(H/'fresh-validation-catalog-v6/catalog.json');artifact={'path':str(H/'fresh-validation-catalog-v6/catalog.json'),'sha256':a.bind(H/'fresh-validation-catalog-v6/catalog.json')}
    blends=0
    for name,d in {(r['name'],r['dimension']) for r in cat['recipes']}:
        recipes=[r for r in cat['recipes'] if (r['name'],r['dimension'])==(name,d)]
        for r in recipes:
            if not r.get('composition'):continue
            parent=r['composition']['parent_recipe_key'].split('/')[-1];local=r['composition']['local_recipe_key'].split('/')[-1]
            expected={parent,local,r['label']};assert set(dependency_labels(recipes,r['label']))==expected
            assert dependency_labels(recipes,r['label'],'scoring')==[r['label']]
            receipts={r['label']:{'placement_seconds':1.,'score_seconds':2.} for r in recipes}
            result=resolve(a,unknown_spec(artifact),recipes,r['label'],receipts,receipts)
            assert result['metrics']['query_placement_seconds']==3 and result['metrics']['query_scoring_seconds']==2
            receipts[parent]['placement_seconds']=None
            assert resolve(a,unknown_spec(artifact),recipes,r['label'],receipts,receipts)['metrics']['query_placement_seconds'] is None
            blends+=1
    assert blends==64
    negative=[]
    def reject(name, action):
        try:action()
        except (AssertionError,KeyError):negative.append({'fixture':name,'rejected':True})
        else:raise AssertionError(name)
    bad=copy.deepcopy(template);bad['where']={'representation':bad['where']['representation']}
    reject('ambiguous_cost_row',lambda:resolve_metric(a,bad))
    bad=copy.deepcopy(template);bad['column']='nonexistent_metric';reject('missing_cost_column',lambda:resolve_metric(a,bad))
    bad=copy.deepcopy(template);bad['artifact']['sha256']='0'*64;reject('changed_cost_artifact',lambda:resolve_metric(a,bad))
    for value in [-1,float('nan'),float('inf'),True]:reject('invalid_cost_'+str(value),lambda value=value:number(value))
    reject('unknown_without_reason',lambda:resolve_metric(a,{'kind':'unknown','unit':'seconds','scope':'fixture'}))
    cycle=[{'name':'fixture','dimension':2,'label':'a','kind':'fine_parent_policy','policy':{'15':'exclusive_fine','250':'a'}}]
    reject('cyclic_dependency',lambda:dependency_labels(cycle,'a'))
    reject('duplicate_dependency_label',lambda:dependency_labels(cycle+cycle,'a'))
    broken=copy.deepcopy(recipes);target=next(r for r in broken if r.get('composition'))
    target['composition']['parent_recipe_key']='different-case-2d/missing'
    reject('cross_case_dependency',lambda:dependency_labels(broken,target['label']))
    return {'real_numeric_or_unknown_CSV_cells':checked,'blank_cells_preserved_unknown':unknown,'actual_composite_dependency_graphs':blends,
        'shared_parent_counted_once':True,'composite_scoring_does_not_require_dependency_metric_scoring':True,'unknown_parent_cost_propagates':True,
        'negative_checks':negative}


def design_checks(a):
    mainpath=H/'fresh-validation-catalog-v6/catalog.json';main=read(mainpath)
    widepath=H/'fresh-wide-catalog-v1/catalog.json';wide=read(widepath)
    artifact={'path':str(mainpath),'sha256':a.bind(mainpath)}
    w=SimpleNamespace(mode='fresh',intent_path=H/'qualification-only-metadata-fixture.json',recipes=main['recipes'],bind=a.bind)
    groups={'main':main['recipes'],'wide':wide['recipes'],'retained':[r for r in main['recipes'] if r['name']=='openalex']+[
        {'name':'openalex','dimension':d,'label':'retained_incumbent','kind':'retained_incumbent'} for d in [2,3]]}
    w.contract={};assessment={'status':'frozen_final_assessment_before_fresh_outcomes','main_intent_name':w.intent_path.name,
        'score_witness_positions':np.linspace(0,2047,32).astype(int).tolist(),'blocks':{},
        'implementation_bindings':{f:sha(Path(__file__).parent/f) for f in CODE}}
    for kind,recipes in groups.items():
        nref={'main':262144,'wide':1048576,'retained':217782}[kind];budgets=[15,250,2000,16000]+([64000] if kind=='wide' else [])
        contract={'contrasts':{},'decision_rule':{'assessment_block':kind,'schema':'quality_cohort_transition_cost_v1'},
            'cohorts':{'axes_by_representation':{}},'cost_basis':{'artifacts':[artifact]}}
        block={'report_stage':'fixture-not-a-fresh-report','rules':{},'costs':{}}
        for name,d in {(r['name'],r['dimension']) for r in recipes}:
            case=f'{name}-{d}d';labels=[r['label'] for r in recipes if (r['name'],r['dimension'])==(name,d)]
            control='retained_incumbent' if kind=='retained' else 'small_whole250'
            columns=[{'candidate':label,'control':control,'budget':b,'minimum_delta':0. if b==15 else -.005} for label in labels if label!=control for b in budgets]
            fixture={'name':name,'dimension':d,'references':nref,'budgets':budgets,'contrasts':columns,'cohorts':{'boundary':{}}}
            contract['contrasts'][case]=columns;contract['cohorts']['axes_by_representation'][name]=['boundary']
            block['rules'][case]=[fixture_rule(fixture,label) for label in labels if label!=control]
            block['costs'][case]={label:unknown_spec(artifact) for label in labels}
        assessment['blocks'][kind]=block
        if kind=='main':w.contract=contract
        elif kind=='wide':
            contract.update(catalog={'path':str(widepath),'sha256':a.bind(widepath)},recipe_keys=[r['recipe_key'] for r in recipes]);w.contract['wide_reference_comparison']=contract
        else:w.contract['incumbent_comparison']=contract
    coverage=validate_design(w,assessment,require_qualification=False)
    assert {k:v['recipes'] for k,v in coverage.items()}=={'main':224,'wide':32,'retained':30}
    case=next(iter(assessment['blocks']['main']['rules']));label=assessment['blocks']['main']['rules'][case][0]['candidate']
    mutations=[('missing_population',lambda x:x['blocks'].pop('retained')),
        ('missing_candidate_rule',lambda x:x['blocks']['main']['rules'][case].pop()),
        ('wrong_reference_population',lambda x:x['blocks']['main']['rules'][case][0].update(references=217782)),
        ('changed_frozen_margin',lambda x:x['blocks']['main']['rules'][case][0]['contrasts'][0].update(minimum_delta=.1)),
        ('missing_lifecycle_component',lambda x:x['blocks']['main']['costs'][case][label]['components'].pop('source_and_graph')),
        ('unknown_cost_metric_name',lambda x:x['blocks']['main']['rules'][case][0]['cost_limits'].update(unbound_metric=1)),
        ('missing_witness',lambda x:x['score_witness_positions'].pop()),
        ('wrong_code_hash',lambda x:x['implementation_bindings'].update({'fresh_lifecycle_costs.py':'0'*64})),
        ('dropped_cohort_axis',lambda x:x['blocks']['main']['rules'][case][0]['cohort_guard'].update(axes=['different_axis']))]
    checks=[]
    for name,mutate in mutations:
        fixture=copy.deepcopy(assessment);mutate(fixture)
        try:validate_design(w,fixture,require_qualification=False)
        except AssertionError:checks.append({'fixture':name,'rejected':True})
        else:raise AssertionError(name)
    try:validate_design(w,assessment)
    except KeyError:checks.append({'fixture':'missing_implementation_qualification','rejected':True})
    else:raise AssertionError('Unqualified final consumer accepted')
    fixture=copy.deepcopy(assessment);proof=H/'fresh-report-qualification-v1'
    fixture['implementation_qualification']={'path':str(proof),'summary_sha256':sha(proof/'summary.json')}
    try:validate_design(w,fixture)
    except KeyError:checks.append({'fixture':'incomplete_report_only_qualification','rejected':True})
    else:raise AssertionError('Report-only proof accepted for entire final consumer')
    return {'metadata_recipe_coverage':coverage,'negative_checks':checks,'scope':'Only schema/dependency coverage; fixture rules and unknown costs are not a nomination.'}


def wrapper_checks(out):
    """Mock only the engine body: the real wrapper must put its check first."""
    root=out/'wrapper-fixtures';root.mkdir();checks=[]
    for kind,module in run_fresh_checked.ENGINES.items():
        folder=root/kind;folder.mkdir();base=folder/'main.json'
        write(base,{'mode':'fresh','fixture_only':True})
        companion=folder/'companion.json'
        value={'mode':'fresh','base_intent_name':base.name,'main_intent':{'path':str(base),'sha256':sha(base)},'fixture_only':True}
        write(companion,value);name=base.name if kind=='main_source' else companion.name
        engine=Path(__file__).parent/(module+'.py')
        block={'implementation_bindings':{str(engine):sha(engine)}}
        w=SimpleNamespace(contract={**block,'wide_reference_comparison':block})
        assessment={'blocks':{'wide':{'intent_name':name},'retained':{'intent_name':name}}}
        runout=folder/'output';runout.mkdir();calls=[]
        def body(intent_name):
            check=read(runout/'final-assessment-design-check.json');assert check['status']=='passed'
            calls.append(intent_name);write(runout/'summary.json',{'status':'complete','mode':'fresh',
                'intent_sha256':sha(folder/intent_name),'fixture_payload':'preserved','fresh_queries_opened':False})
        with patch.object(run_fresh_checked,'H',folder),patch.dict(os.environ,{'TRANSFER_OUT':str(runout)}),\
             patch('fresh_final_assessment.opening_check',return_value=(w,assessment,{'status':'passed','fixture_only':True})),\
             patch.object(run_fresh_checked.importlib,'import_module',return_value=SimpleNamespace(run=body)):
            run_fresh_checked.run(kind,name)
        s=read(runout/'summary.json');assert calls==[name] and s['fixture_payload']=='preserved'
        assert s['final_assessment_check_sha256']==sha(runout/'final-assessment-design-check.json')
        checks.append({'engine':kind,'check_written_before_mock_engine':True,'summary_payload_preserved':True})
    return checks


def run():
    tick=time.monotonic();out=Path(os.environ['TRANSFER_OUT']);a=Audit();a.bind(H/INTENT);intent=read(H/INTENT)
    assert intent['status']=='final_assessment_implementation_qualification_not_nomination';write(out/'intent.json',intent)
    for item in intent['completed_audits']:
        root,_=a.stage(item['stage']);a.bind(root/'summary.json',item['summary_sha256'])
    costs=cost_checks(a);design=design_checks(a);wrappers=wrapper_checks(out);cases=real_cases(a,out)
    assert len(cases)==6 and sum(r['maps'] for r in cases)==26
    for f,v in [('cost-checks.json',costs),('design-checks.json',design),('wrapper-checks.json',wrappers),('case-qualification.json',cases)]:write(out/f,v)
    write(out/'bindings.json',a.bindings)
    write(out/'summary.json',{'status':'complete','utc':now(),'seconds':time.monotonic()-tick,
        'actual_exposed16_cases':6,'actual_recipe_population_paths':26,'scalar_geometric_cells':sum(r['scalar_geometric_cells'] for r in cases),
        'maximum_scalar_geometric_error':max(r['maximum_scalar_geometric_error'] for r in cases),
        'decision_fixture_paths':sum(r['decision_paths'] for r in cases),'metadata_coverage':design['metadata_recipe_coverage'],
        'design_negative_checks':len(design['negative_checks']),'geometric_corruption_check':True,'wrapper_mock_engine_checks':len(wrappers),
        'cost_checks':costs,'verified_bindings':len(a.bindings),'bindings_sha256':sha(out/'bindings.json'),
        'final_assessment_qualified_code':{f:sha(Path(__file__).parent/f) for f in CODE},
        'files':{f:sha(out/f) for f in ['cost-checks.json','design-checks.json','wrapper-checks.json','case-qualification.json']},
        'fresh_queries_opened':False,'scientific_comparisons':False,'final_rules_frozen':False,
        'scope':'Six actual old16-query cases test assembled report/arithmetic/geometric/cost/decision paths in2D/3D at262K,1M and217782 references. Mock engines test wrapper ordering only; unchanged numerical source engines retain their separate qualification. Metadata coverage is not actual new-recipe replay, nomination or a cost estimate. Exact final design and remaining232/104/30 recipe qualifications are still required.'})
    assert sum(p.stat().st_blocks*512 for p in out.rglob('*') if p.is_file())<32*2**20


if __name__=='__main__':
    with threadpool_limits(limits=2):run()
