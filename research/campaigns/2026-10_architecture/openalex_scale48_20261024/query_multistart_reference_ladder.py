"""R19's unchanged winning inserter on one nested projection-reference ladder."""
from .common import *
from . import query_multistart as original
from . import query_multistart_v2 as repaired
from . import query_lines
from . import reference_query_extension_score_v2 as scorer
from . import reference_scaling as scaling
from .queue_phase_v11 import injected
from .stage_benchmarks import job
from .scheduler_phase_v3 import validate as validate_job
import numpy as np
import sys

REG=ROOT/'registrations/round19-nested-reference-ladder-v1.json'
QUAL=ROOT/'reports/query-multistart-reference-ladder-qualification-v1.json'
BASE=ROOT/'reports/query-multistart-reference-ladder'
FORECAST=BASE/'prospective8m-forecast.json'
INITIAL=[1000000,2000000]
COUNTS=[1000000,2000000,4000000,8000000]


def case(count):
    n=int(count);assert n in COUNTS;tag=f'{n//1000000}m';prefix='r19-ladder-ref'+tag
    name=f'reference{tag}'+('-projection' if n<4000000 else '')+'-N2-fixed512-cold1000-fermi-u65536-s42'
    return dict(count=n,tag=tag,prefix=prefix,name=name,panel=f'projection-{n}',fit=ROOT/'fits'/name/'fit.json',
        query_registration=ROOT/'registrations'/(prefix+'-query.json'),line_registration=ROOT/'registrations'/(prefix+'-line.json'),
        comparison=ROOT/'reports'/(prefix+'-comparison-v1.json'),gate=BASE/(tag+'-gate.json'))


def score_path(n,method):
    c=case(n);return ROOT/'scores'/c['name']/method/c['panel']/'summary.json'


def tile_path(n,method):
    c=case(n);return ROOT/'tile-scores'/c['name']/method/c['panel']/'summary.json'


def placement(n,method):return ROOT/'placements'/case(n)['name']/method/'dev_queries.00000000-4096.json'


def validate():
    repaired.validate();q=read(QUAL);r=read(REG)
    assert q['status']=='passed' and q['source']==r['source']==bind(Path(__file__))
    assert r['qualification']==bind(QUAL)
    for b in q['bound_sources']:assert bind(b['path'])==b
    assert read(original.paths(4000000)[3])['four_million_replication_gate']


def validate_case(path):
    validate();r=read(path)
    assert r['ladder_registration']==bind(REG) and r['gates']==read(REG)['gates']
    assert r['parent_fit']==bind(ROOT/'fits'/r['parent_name']/'fit.json')
    return r


def place(count):
    validate();c=case(count);assert c['count']!=4000000
    if c['count']==8000000:assert read(FORECAST)['extension_admitted']
    def publish(path,value):repaired.publish(path,dict(value,nested_reference_ladder=bind(REG)))
    f=injected(original.place,paths=lambda n:(c['tag'],c['prefix'],c['query_registration'],c['gate']),
        validate=validate_case,task=repaired.task,write=publish)
    assert f.__code__ is original.place.__code__;f(c['count'])


def score(count,method):
    validate();c=case(count)
    registration=c['query_registration'] if method in original.METHODS else c['line_registration']
    if c['count']==8000000:assert read(FORECAST)['extension_admitted']
    def publish(path,value):
        identity=dict(value['identity'],source_support_rows=2000000,fitted_reference_count=c['count'],
            root_hierarchy_recipe='256 coarse owners subdivided to512',
            training_rows_field_semantics='Fitted reference rows; actual coarse support is2M.')
        write(path,dict(value,identity=identity,source_support_rows=2000000,nested_reference_ladder=bind(REG),
            numerical_scorer_unchanged=True,score_adapter=bind(Path(__file__))))
    f=injected(scorer.run,write=publish);assert f.__code__ is scorer.run.__code__
    f(registration,c['name'],method)


def readout(count):
    validate();c=case(count)
    def publish(path,value):
        value=dict(value);value.pop('advance_to_4m',None);value.pop('four_million_replication_gate',None)
        immutable(path,dict(value,gate_passed=all(value['gate_components'].values()),
            source_support_rows=2000000,reference_count=c['count'],reference_role='proj_8m',
            ladder_registration=bind(REG),no_automatic_further_scale=True,source=bind(Path(__file__))))
    f=injected(original.readout,paths=lambda n:(c['tag'],c['prefix'],c['query_registration'],c['gate']),
        validate=validate_case,immutable=publish)
    assert f.__code__ is original.readout.__code__;f(c['count'])


def stage_count(count):
    validate();c=case(count);n=c['count'];assert n in [*INITIAL,8000000]
    if n==8000000:assert read(FORECAST)['extension_admitted']
    f=read(c['fit']);gates=read(REG)['gates']
    if n in INITIAL:
        methods=['querylines8_s1','querylines8_s2']
        immutable(c['line_registration'],dict(status='registered',parent_name=c['name'],parent_fit=bind(c['fit']),
            query_methods=methods,qualification=bind(ROOT/'reports/query-lines-qualification-v1.json'),
            reference_count=n,source_support_rows=2000000,ladder_registration=bind(REG),source=bind(Path(__file__)),registered_utc=now()))
        job(c['prefix']+'-line',[PYTHON,'-m',MODULE+'.query_lines',c['line_registration']],
            seconds=600,threads=4,memory=6,disk=.02,outputs=[placement(n,m) for m in methods],
            dependencies=[c['line_registration'],placement(n,'querygeometry_source15_r1'),QUAL],priority=38)
    immutable(c['query_registration'],dict(status='registered',parent_name=c['name'],parent_fit=bind(c['fit']),
        query_methods=original.METHODS,primary_method=original.PRIMARY,baseline=original.BASELINE,
        qualification=bind(repaired.core.QUAL),reference_count=n,source_support_rows=2000000,panel=c['panel'],
        gates=gates,ladder_registration=bind(REG),source=bind(Path(__file__)),registered_utc=now()))
    job(c['prefix']+'-multi',[PYTHON,'-m',MODULE+'.query_multistart_reference_ladder','place',n],
        seconds=600,threads=4,memory=12 if n==8000000 else 6,disk=.03,outputs=[placement(n,m) for m in original.METHODS],
        dependencies=[c['query_registration'],placement(n,original.BASELINE),QUAL,*([FORECAST] if n==8000000 else [])],priority=38)
    methods=[*(['querylines8_s1','querylines8_s2'] if n in INITIAL else []),*original.METHODS]
    for method in methods:
        sp=score_path(n,method);tp=tile_path(n,method)
        job(c['prefix']+'-'+method+'-score',[PYTHON,'-m',MODULE+'.query_multistart_reference_ladder','score',n,method],
            gpu=True,seconds=300,threads=4,memory=16 if n==8000000 else 8,disk=.03,outputs=[sp],
            dependencies=[placement(n,method),QUAL,*([FORECAST] if n==8000000 else [])],priority=27)
        job(c['prefix']+'-'+method+'-tile',[PYTHON,'-m',MODULE+'.tile_retrieval',sp],
            seconds=600,threads=4,memory=20 if n==8000000 else 8,disk=.03,outputs=[tp],dependencies=[sp],priority=35)
        ep=ROOT/'reports/source-excess'/c['name']/(method+'.json')
        job(c['prefix']+'-'+method+'-excess',[PYTHON,'-m',MODULE+'.source_excess',sp,ep],
            seconds=300,threads=2,memory=4,disk=.01,outputs=[ep],dependencies=[sp],priority=35)
    cr=ROOT/'registrations'/(c['prefix']+'-comparison.json')
    immutable(cr,dict(control=str(score_path(n,original.BASELINE)),
        candidates={m:str(score_path(n,m)) for m in original.METHODS},output=str(c['comparison']),master=bind(REG)))
    job(c['prefix']+'-compare',[PYTHON,'-m',MODULE+'.reference_comparison',cr],seconds=300,threads=2,memory=6,disk=.02,
        outputs=[c['comparison']],dependencies=[cr,score_path(n,original.BASELINE),*[score_path(n,m) for m in original.METHODS]],priority=35)
    job(c['prefix']+'-readout',[PYTHON,'-m',MODULE+'.query_multistart_reference_ladder','readout',n],seconds=300,threads=2,memory=4,
        disk=.02,outputs=[c['gate']],dependencies=[c['comparison'],tile_path(n,original.BASELINE),tile_path(n,original.PRIMARY)],priority=35)
    print('R19 nested projection count staged',n,flush=True)


def forecast():
    validate();assert not any(placement(8000000,m).exists() or score_path(8000000,m).exists() for m in original.METHODS)
    gp=read(ROOT/'registrations/public-dev-metadata-v1.json')['datasets']['openalex-denseon']['groups'];groups=scaling.array(gp)
    records=[];common_ids=None
    for method in original.METHODS:
        scores=[];values=[]
        for n in [1000000,2000000,4000000]:
            p=score_path(n,method);r,a=scaling.load(p)
            assert r['reference_count']==n and r['identity']['fit']==bind(case(n)['fit'])
            if common_ids is None:common_ids=r['identity']['query_ids_sha256']
            assert r['identity']['query_ids_sha256']==common_ids
            scores.append(bind(p));values.append(a['recall'])
        values=np.stack(values);means=values.mean(1);models=scaling.models(means);draws=scaling.draws(values,groups)
        boot=scaling.models(draws)
        records.append(dict(method=method,counts=[1000000,2000000,4000000],sources=scores,means=means.tolist(),
            models={k:v.tolist() for k,v in models.items()},
            bootstrap_ci95={k:np.quantile(v,[.025,.975],axis=0).tolist() for k,v in boot.items()},
            no_change_prediction=means[-1].tolist(),no_change_ci95=np.quantile(draws[:,-1],[.025,.975],axis=0).tolist()))
    gate_paths=[case(n)['gate'] for n in INITIAL];admitted=all(read(p)['gate_passed'] for p in gate_paths)
    immutable(FORECAST,dict(status='complete',registration=bind(REG),records=records,budget_labels=a['budget_labels'].tolist(),
        query_ids_sha256=common_ids,source_support_rows=2000000,forecast_reference_count=8000000,
        extension_admitted=admitted,initial_gates=[bind(p) for p in gate_paths],existing4m_gate=bind(original.paths(4000000)[3]),
        new8m_placement_or_score_exists_before_forecast=False,source=bind(Path(__file__)),completed_utc=now(),
        interpretation='Prospective8M query-placement result on previously fitted references. Original8M line-search/density outcomes were already public; no unseen-map or protected-query claim. Three lower scales estimate descriptive models, not universal laws.'))
    print('R19 nested8M predictions frozen; conditional extension',admitted,flush=True)


def advance():
    validate();r=read(FORECAST);assert r['registration']==bind(REG)
    if r['extension_admitted']:
        stage_count(8000000)
        job('r19-ladder-8m-forecast-check',[PYTHON,'-m',MODULE+'.query_multistart_reference_ladder','check'],
            seconds=300,threads=2,memory=6,disk=.03,outputs=[BASE/'prospective8m-check.json'],
            dependencies=[FORECAST,case(8000000)['gate'],*[score_path(8000000,m) for m in original.METHODS]],priority=35)
    immutable(BASE/'8m-stage-decision.json',dict(status='complete',registration=bind(REG),forecast=bind(FORECAST),
        extension_admitted=r['extension_admitted'],no_parameter_change=True,completed_utc=now()))


def check():
    validate();f=read(FORECAST);assert f['extension_admitted'];groups=scaling.array(read(ROOT/'registrations/public-dev-metadata-v1.json')['datasets']['openalex-denseon']['groups'])
    records=[]
    for record in f['records']:
        method=record['method'];p=score_path(8000000,method);r,a=scaling.load(p)
        assert r['completed_utc']>f['completed_utc'] and r['identity']['query_ids_sha256']==f['query_ids_sha256']
        values=np.stack([*[scaling.load(score_path(n,method))[1]['recall'] for n in [1000000,2000000,4000000]],a['recall']])
        means=values.mean(1);draws=scaling.draws(values,groups);boot=scaling.models(draws[:,:3]);errors={}
        for kind in ['linear','power','no_change']:
            prediction=np.asarray(record['no_change_prediction'] if kind=='no_change' else record['models'][kind+'_prediction_bounded'])
            prediction_draws=draws[:,2] if kind=='no_change' else boot[kind+'_prediction_bounded']
            errors[kind]=dict(prediction=prediction.tolist(),observed_minus_predicted=(means[3]-prediction).tolist(),
                ci95=np.quantile(draws[:,3]-prediction_draws,[.025,.975],axis=0).tolist())
        records.append(dict(method=method,observed_score=bind(p),observed_means=means[3].tolist(),errors=errors,
            four_to_eight_change=(means[3]-means[2]).tolist(),
            four_to_eight_ci95=np.quantile(draws[:,3]-draws[:,2],[.025,.975],axis=0).tolist()))
    immutable(BASE/'prospective8m-check.json',dict(status='complete',registration=bind(REG),forecast=bind(FORECAST),records=records,
        source=bind(Path(__file__)),completed_utc=now()))


def qualify():
    repaired.validate();assert read(original.paths(4000000)[3])['four_million_replication_gate']
    rows=[];last_ids=last_owners=common_queries=None;teachers=[]
    for n in COUNTS:
        c=case(n);f=read(c['fit']);p=read(f['partition']['path'])
        assert f['reference_count']==f['fitted_rows']==n and f['reference_role']=='proj_8m'
        assert f['panel']==c['panel'] and not f['query_interactions'] and p['realized_leaves']==512
        teacher=read(p['original_teacher']['path']);assert teacher['training_rows']==2000000
        ids=scaling.array(p['ids']);owners=scaling.array(p['owner']);assert len(ids)==len(owners)==n+4096
        if last_ids is not None:
            np.testing.assert_array_equal(ids[:len(last_ids)],last_ids);np.testing.assert_array_equal(owners[:len(last_owners)],last_owners)
        if common_queries is None:common_queries=(ids[n:].copy(),owners[n:].copy())
        else:
            np.testing.assert_array_equal(ids[n:],common_queries[0]);np.testing.assert_array_equal(owners[n:],common_queries[1])
        last_ids,last_owners=ids[:n].copy(),owners[:n].copy();teachers.append(p['original_teacher'])
        assert placement(n,'querygeometry_source15_r1').exists()
        if n!=4000000:assert all(not placement(n,m).exists() and not score_path(n,m).exists() for m in original.METHODS)
        if n in INITIAL:assert not placement(n,original.BASELINE).exists()
        rows.append(dict(count=n,fit=bind(c['fit']),partition=f['partition'],panel=c['panel']))
    assert all(t==teachers[0] for t in teachers)
    for f in [original.place,original.readout,scorer.run]:assert injected(f).__code__ is f.__code__
    x=np.arange(3);linear=.6-.05*x[:,None]+np.arange(6)[None,:]*.01
    np.testing.assert_allclose(scaling.models(linear)['linear_prediction_unbounded'],.45+np.arange(6)*.01,rtol=0,atol=1e-14)
    power=.6*2**(-.2*x[:,None])*np.ones((1,6))
    np.testing.assert_allclose(scaling.models(power)['power_prediction_unbounded'],.6*8**-.2,rtol=0,atol=1e-14)
    fixture=np.arange(3*8*6).reshape(3,8,6)/100+1;groups=np.repeat(np.arange(4),2)
    np.testing.assert_allclose(np.quantile(scaling.draws(fixture,groups)[:,0,0],[.025,.975]),scaling.bootstrap(fixture[0,:,0],groups),atol=1e-14)
    immutable(QUAL,dict(status='passed',source=bind(Path(__file__)),
        bound_sources=[bind(m.__file__) for m in [original,repaired,query_lines,scorer,scaling]],
        cases=rows,nested_ordered_reference_ids_and_owners=True,query_ids_and_owners_identical=True,
        same_two_million_original_teacher=True,numerical_place_score_and_gate_code_objects_preserved=True,
        existing4m_result_reused=True,new1m_2m_8m_four_start_outcomes_absent=True,
        forecast_known_linear_and_power_fixtures=True,paired_draws_match_original=True,
        completed_utc=now()))
    print('R19 nested projection ladder qualified: all four prefixes, roles, owners and frozen model fixtures.',flush=True)


def stage():
    q=read(QUAL);assert q['status']=='passed' and q['source']==bind(Path(__file__))
    prior=read(original.paths(4000000)[2])
    immutable(REG,dict(status='registered',source=bind(Path(__file__)),qualification=bind(QUAL),
        original4m_registration=bind(original.paths(4000000)[2]),original4m_gate=bind(original.paths(4000000)[3]),
        cases=q['cases'],gates=prior['gates'],methods=original.METHODS,primary=original.PRIMARY,baseline=original.BASELINE,
        source_support_rows=2000000,reference_role='proj_8m',owners=512,
        initial_counts=INITIAL,existing_count=4000000,conditional_count=8000000,
        forecast='For each two/four-start checkpoint and all six budgets, fit the unchanged linear-logN and log-power models on1M/2M/4M; retain bounded/unbounded predictions, residuals and paired family intervals. Include no-change. Freeze before any new8M placement or score.',
        advancement='Both1M/2M projection primary gates and the existing4M gate must pass unchanged before8M. Every initial scale/checkpoint and failed guard is retained.',
        literature_extension='Same R19 farthest-first multi-start construction; this is a scale replication, not a new numerical research round.',
        scope='Fixed original2M teacher, nested256-to512 owners and fitted occupancy-reference maps. Existing8M base methods/density are public; new8M multi-start outcomes are prospective. No actual-support change or new reference fit.',
        protected_roles_opened=False,registered_utc=now()))
    for n in INITIAL:stage_count(n)
    deps=[case(n)['gate'] for n in INITIAL]+[score_path(n,m) for n in [*INITIAL,4000000] for m in original.METHODS]
    job('r19-ladder-prospective8m-forecast',[PYTHON,'-m',MODULE+'.query_multistart_reference_ladder','forecast'],
        seconds=300,threads=2,memory=6,disk=.02,outputs=[FORECAST],dependencies=[REG,QUAL,*deps],priority=35)
    job('r19-ladder-prospective8m-admission',[PYTHON,'-m',MODULE+'.query_multistart_reference_ladder','advance'],
        seconds=120,threads=2,memory=4,disk=.02,outputs=[BASE/'8m-stage-decision.json'],dependencies=[FORECAST,QUAL],priority=36)
    for p in (ROOT/'queue').glob('r19-ladder-*.json'):validate_job(read(read(p)['job']['path']),read(ROOT/'campaign.json'))
    print('R19 missing1M/2M projection comparisons queued;8M requires gates and a frozen forecast.',flush=True)


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
