"""R28 independent-query evaluation with unchanged qualified 2D kernels."""
from .common import *
from . import dimensional_annealing as experiment
from . import query_multistart as starts
from . import query_multistart_v2 as repaired
from . import reference_query_extension_score_v2 as scorer
from . import support_reference_admission_v2 as admission
from . import reference_voxel_evaluation as voxel
from . import query_voxel_search as nd
from .queue_phase_v11 import injected
from .stage_benchmarks import job
import numpy as np
import sys


REG = ROOT/'registrations/round28-dimensional-annealing-evaluation-v1.json'
QUAL = ROOT/'reports/dimensional-annealing-evaluation-qualification-v1.json'
BASE = ROOT/'reports/dimensional-annealing'
TRANSFER = BASE/'transfer-admitted.json'
ARMS = ['native',*experiment.core.ARMS]
PRIMARY = starts.PRIMARY


def case(support,count,arm):
    c = experiment.case(support,count)
    if arm == 'baseline': arm = 'native'
    assert arm in ARMS
    name = c['baseline']['cold'] if arm=='native' else c['names'][arm]
    key = f'support{c["support"]}m-ref{c["count"]//1000000}m-{arm}'
    return dict(c,arm=arm,name=name,key=key,fit=ROOT/'fits'/name/'fit.json',
        query_registration=ROOT/'registrations/dimensional-annealing'/(key+'-query.json'),
        gate=BASE/(key+'-gate.json'))


def placement(c,method):
    return ROOT/'placements'/c['name']/method/'dev_queries.00000000-4096.json'


def staged(support,count):
    return BASE/f'support{int(support)}m-ref{int(count)//1000000}m-evaluation-staged.json'


def validate():
    experiment.validate(); repaired.validate(); admission.original.validate()
    q = read(QUAL); assert q['status']=='passed' and q['source']==bind(Path(__file__))
    for b in q['bound_sources']: assert bind(b['path'])==b
    if REG.exists():
        r=read(REG);assert r['source']==bind(Path(__file__)) and r['qualification']==bind(QUAL)
        assert r['source_registration']==bind(experiment.MASTER)


def validate_case(path):
    validate();r=read(path)
    assert r['evaluation_registration']==bind(REG) and r['qualification']==bind(repaired.core.QUAL)
    assert r['parent_fit']==bind(ROOT/'fits'/r['parent_name']/'fit.json')
    return r


def publish(path,value):
    path=Path(path)
    if path.name=='dev_queries.00000000-4096.json':
        # R26's qualified 2D branch is an exact numerical replay control.
        predecessor=path.parent.parent/('querynd'+value['method'].removeprefix('query'))/path.name
        if predecessor.exists():
            old=read(predecessor);assert old['fit']==value['fit']
            np.testing.assert_array_equal(np.load(old['coordinates']['path']),np.load(value['coordinates']['path']))
            value=dict(value,existing_nd_two_dimensional_replay=bind(predecessor))
        value=dict(value,annealing_evaluation_registration=bind(REG),annealing_evaluation_qualification=bind(QUAL))
    repaired.publish(path,value)


def place(support,count,arm):
    validate();c=case(support,count,arm)
    function=injected(starts.place,
        paths=lambda n:(c['key'],'r28-'+c['key'],c['query_registration'],c['gate']),
        validate=validate_case,task=repaired.task,write=publish)
    assert function.__code__ is starts.place.__code__
    function(c['count'])


def score(support,count,arm,method):
    validate();c=case(support,count,arm);validate_case(c['query_registration'])
    def annotated(path,value):
        identity=dict(value['identity'],source_support_rows=c['support']*1000000,
            fitted_reference_count=c['count'],dimension=2,root_hierarchy_recipe='direct512METIS',
            training_rows_field_semantics='Fitted reference count; actual source support is source_support_rows.')
        write(path,dict(value,identity=identity,source_support_rows=c['support']*1000000,
            annealing_evaluation_registration=bind(REG),numerical_scorer_unchanged=True,score_adapter=bind(Path(__file__))))
    injected(scorer.run,write=annotated)(c['query_registration'],c['name'],method)


def existing_outputs():
    result=set()
    for p in (ROOT/'queue').glob('*.json'):
        e=read(p)
        if (ROOT/'queue-cancelled'/p.name).exists() or (ROOT/'jobs'/e['id']/'receipt.json').exists():continue
        assert e['job']==bind(e['job']['path']);result.update(read(e['job']['path'])['expected_outputs'])
    return result


def ensure_job(producers,identifier,argv,**kwargs):
    outputs=list(map(str,kwargs['outputs']))
    covered=[Path(p).exists() or p in producers for p in outputs]
    if all(covered):return
    assert not any(covered), (identifier,'partially registered multi-output job')
    job(identifier,argv,**kwargs);producers.update(outputs)


def base_queries(c,producers):
    out=ROOT/'reports/support-reference-query-admissions'/(c['name']+'.json')
    if out.exists():
        assert read(out)['fit']==bind(c['fit']);return
    # Admit missing outputs only; R25's earlier PCA/micro/Fermi and density
    # work is shared without duplicating producers or rewriting observations.
    function=admission.adapted()[0]
    injected(function,job=lambda i,a,**k:ensure_job(producers,i,a,**k))(c['name'])


def comparison(c,label,control,candidate):
    rp=ROOT/'registrations/dimensional-annealing'/(c['key']+'-'+label+'.json')
    out=BASE/(c['key']+'-'+label+'.json')
    immutable(rp,dict(control=str(control),candidates={c['key']:str(candidate)},output=str(out),master=bind(REG)))
    job('r28-'+c['key']+'-'+label,[PYTHON,'-m',MODULE+'.reference_comparison',rp],seconds=300,
        threads=2,memory=6,disk=.02,outputs=[out],dependencies=[control,candidate],priority=35)
    return out


def stage_case(support,count):
    validate();support,count=int(support),int(count);source=read(experiment.case(support,count)['source_report'])
    if (support,count)==experiment.CASES[0]:assert source['primary_source_gate_passed']
    else:assert read(TRANSFER)['transfer_admitted']
    producers=existing_outputs()
    for arm in ARMS:
        c=case(support,count,arm);f=read(c['fit']);assert f['dimension']==2 and f['reference_count']==count
        base_queries(c,producers)
        rp=c['query_registration']
        immutable(rp,dict(status='registered',parent_name=c['name'],parent_fit=bind(c['fit']),
            query_methods=starts.METHODS,primary_method=PRIMARY,baseline=starts.BASELINE,
            qualification=bind(repaired.core.QUAL),evaluation_registration=bind(REG),
            reference_count=count,source_support_rows=support*1000000,panel=c['panel'],
            source=bind(Path(__file__)),registered_utc=now()))
        prefix='r28-'+c['key']
        ensure_job(producers,prefix+'-multi',[PYTHON,'-m',MODULE+'.dimensional_annealing_evaluation','place',support,count,arm],
            seconds=600,threads=4,memory=6,disk=.03,outputs=[placement(c,m) for m in starts.METHODS],
            dependencies=[rp,QUAL,placement(c,starts.BASELINE)],priority=38)
        for method in starts.METHODS:
            sp=voxel.score_path(c,method);tp=voxel.tile_path(c,method)
            ensure_job(producers,prefix+'-'+method+'-score',[PYTHON,'-m',MODULE+'.dimensional_annealing_evaluation','score',support,count,arm,method],
                gpu=True,seconds=300,threads=4,memory=8 if count==1000000 else 16,disk=.03,
                outputs=[sp],dependencies=[placement(c,method),QUAL],priority=27)
            ensure_job(producers,prefix+'-'+method+'-tile',[PYTHON,'-m',MODULE+'.tile_retrieval',sp],
                seconds=600,threads=4,memory=6 if count==1000000 else 12,disk=.03,
                outputs=[tp],dependencies=[sp],priority=35)
            ep=ROOT/'reports/source-excess'/c['name']/(method+'.json')
            ensure_job(producers,prefix+'-'+method+'-excess',[PYTHON,'-m',MODULE+'.source_excess',sp,ep],
                seconds=300,threads=2,memory=4,disk=.01,outputs=[ep],dependencies=[sp],priority=35)
    native=case(support,count,'native');extra=case(support,count,'native250')
    for arm in ARMS[1:]:
        c=case(support,count,arm)
        outputs=[comparison(c,'native2d',voxel.score_path(native,PRIMARY),voxel.score_path(c,PRIMARY)),
            comparison(c,'own-line2',voxel.score_path(c,starts.BASELINE),voxel.score_path(c,PRIMARY)),
            comparison(c,'ff4-vs-ff2',voxel.score_path(c,starts.METHODS[0]),voxel.score_path(c,PRIMARY))]
        if arm!='native250':outputs.append(comparison(c,'extra-dose',voxel.score_path(extra,PRIMARY),voxel.score_path(c,PRIMARY)))
        dp=BASE/(c['key']+'-density-comparison.json')
        job('r28-'+c['key']+'-density-compare',[PYTHON,'-m',MODULE+'.dimensional_annealing_evaluation','density_pair',support,count,arm],
            seconds=600,threads=1,memory=3,disk=.01,outputs=[dp],
            dependencies=[voxel.density_path(native),voxel.density_path(c)],priority=35)
        job('r28-'+c['key']+'-readout',[PYTHON,'-m',MODULE+'.dimensional_annealing_evaluation','readout',support,count,arm],
            seconds=300,threads=2,memory=4,disk=.02,outputs=[c['gate']],
            dependencies=[*outputs,voxel.tile_path(native,PRIMARY),voxel.tile_path(extra,PRIMARY),voxel.tile_path(c,PRIMARY)],priority=35)
    immutable(staged(support,count),dict(status='complete',registration=bind(REG),source_report=bind(experiment.case(support,count)['source_report']),
        arms=ARMS,all_primary_outputs_retained=True,completed_utc=now()))


def density_pair(support,count,arm):
    function=injected(voxel.density_pair,validate=validate,case=case,BASE=BASE,REG=REG)
    assert function.__code__ is voxel.density_pair.__code__;function(support,count,arm)


def readout(support,count,arm):
    validate();c=case(support,count,arm)
    groups=nd.array(read(ROOT/'registrations/public-dev-metadata-v1.json')['datasets']['openalex-denseon']['groups'])
    comparisons={};checks={}
    for label,control_arm in [('native2d','native'),('extra-dose','native250')]:
        if arm=='native250' and control_arm=='native250':continue
        control=case(support,count,control_arm);path=BASE/(c['key']+'-'+label+'.json');d=read(path)
        assert d['control']==bind(voxel.score_path(control,PRIMARY)) and len(d['records'])==1
        record=d['records'][0];assert record['score']==bind(voxel.score_path(c,PRIMARY))
        tile=nd.paired_tile(voxel.tile_path(control,PRIMARY),voxel.tile_path(c,PRIMARY),groups)
        current=voxel.gate_checks(record,tile['ci95'],read(experiment.MASTER)['query_gates'])
        checks.update({label+'_'+k:v for k,v in current.items()})
        comparisons[label]=dict(global_comparison=record,tile_comparison=tile,comparison=bind(path))
    immutable(c['gate'],dict(status='complete',registration=bind(REG),source_registration=bind(experiment.MASTER),
        source_support_rows=c['support']*1000000,reference_count=c['count'],arm=arm,
        primary_method=PRIMARY,query_gate_passed=all(checks.values()),gate_components=checks,
        comparisons=comparisons,loading_and_source_coverage_identical=True,
        density_comparison=str(BASE/(c['key']+'-density-comparison.json')),
        uncertainty='Pointwise public-development identity-family intervals; two planned candidates, without multiplicity, fit-seed or adaptive-selection adjustment.',
        source=bind(Path(__file__)),completed_utc=now()))


def admit():
    validate();c=experiment.case(*experiment.CASES[0]);source=read(c['source_report'])
    assert source['registration']==bind(experiment.MASTER)
    passed=source['primary_source_gate_passed']
    immutable(BASE/'initial-source-admission.json',dict(status='complete',source_report=bind(c['source_report']),
        source_gate_passed=passed,registration=bind(REG),completed_utc=now()))
    if passed:
        stage_case(*experiment.CASES[0])
        gates=[case(*experiment.CASES[0],a)['gate'] for a in ['abrupt250','anneal250']]
        job('r28-transfer-admit',[PYTHON,'-m',MODULE+'.dimensional_annealing_evaluation','transfer'],seconds=300,
            threads=2,memory=4,disk=.3,outputs=[TRANSFER],dependencies=[*gates,REG,QUAL],priority=35)
    else:
        immutable(TRANSFER,dict(status='complete',source_registration=bind(experiment.MASTER),
            registration=bind(REG),transfer_admitted=False,reason='Neither candidate passed source recall against both native controls.',
            cases=[],no_query_evaluation=True,completed_utc=now()))
    print('R28 source admission',passed,flush=True)


def transfer():
    validate();gates=[case(*experiment.CASES[0],a)['gate'] for a in ['abrupt250','anneal250']]
    results=[read(p) for p in gates];assert all(r['registration']==bind(REG) for r in results)
    passed=any(r['query_gate_passed'] for r in results)
    immutable(TRANSFER,dict(status='complete',registration=bind(REG),source_registration=bind(experiment.MASTER),
        candidate_gates=[bind(p) for p in gates],passing_candidates=[r['arm'] for r in results if r['query_gate_passed']],
        transfer_admitted=passed,cases=experiment.CASES[1:] if passed else [],
        original_R25_R26_R27_gates_preserved=True,completed_utc=now()))
    if passed:
        for support,count in experiment.CASES[1:]:
            experiment.voxel.stage_case(support,count);experiment.stage_case(support,count)
            job(f'r28-support{support}m-ref{count//1000000}m-evaluation',
                [PYTHON,'-m',MODULE+'.dimensional_annealing_evaluation','stage_case',support,count],seconds=300,
                threads=2,memory=4,disk=.3,outputs=[staged(support,count)],
                dependencies=[experiment.case(support,count)['source_report'],TRANSFER],priority=35)
    print('R28 matched transfer',passed,flush=True)


def qualify():
    experiment.validate();repaired.validate();admission.original.validate()
    assert read(admission.QUAL)['source']==bind(admission.__file__)
    assert admission.adapted()[1]==1
    assert injected(starts.place,task=repaired.task).__code__ is starts.place.__code__
    assert injected(scorer.run).__code__ is scorer.run.__code__
    assert injected(voxel.density_pair).__code__ is voxel.density_pair.__code__
    assert read(nd.QUAL)['status']=='passed'
    captured=[];written=[]
    def capture_job(identifier,argv,**kwargs):captured.append(dict(id=identifier,argv=argv,**kwargs))
    def fake_bind(path):
        path=Path(path)
        return bind(path) if path.exists() else dict(path=str(path),sha256='synthetic-missing-binding')
    source_path=experiment.case(2,1000000)['source_report']
    fit_paths={case(2,1000000,a)['fit'] for a in ARMS}
    def fake_read(path):
        path=Path(path)
        if path==source_path:return dict(primary_source_gate_passed=True)
        if path in fit_paths:return dict(dimension=2,reference_count=1000000)
        return read(path)
    fake_immutable=lambda path,value:written.append((str(path),value))
    fake_comparison=injected(comparison,job=capture_job,immutable=fake_immutable,bind=fake_bind)
    staged_function=injected(stage_case,validate=lambda:None,read=fake_read,bind=fake_bind,
        base_queries=lambda c,p:None,existing_outputs=lambda:set(),immutable=fake_immutable,
        ensure_job=lambda p,i,a,**k:capture_job(i,a,**k),comparison=fake_comparison,job=capture_job)
    staged_function(2,1000000)
    pairs=[r for r in captured if r['id'].endswith('-extra-dose')]
    assert len(pairs)==2 and {r['id'].split('-ref1m-')[1].split('-extra-dose')[0] for r in pairs}=={'abrupt250','anneal250'}
    assert len([r for r in captured if r['id'].endswith('-multi')])==4
    assert len([r for r in captured if r['id'].endswith('-readout')])==3
    assert all('-pca-' not in r['id'] for r in captured)
    modules=[experiment,starts,repaired,scorer,admission,admission.original,voxel,nd]
    immutable(QUAL,dict(status='passed',source=bind(Path(__file__)),
        bound_sources=[bind(m.__file__) for m in modules],
        corrected_multistart_qualification=bind(repaired.core.QUAL),
        two_dimensional_nd_replay_qualification=bind(nd.QUAL),
        preserved_placement_and_score_and_density_code_objects=True,
        base_query_admission='All new fit registrations authorize every base method. Native queries reuse existing outputs. The qualified heldout-density-prefix adapter preserves kernels and omits only existing producers.',
        all_candidate_maps_are_two_dimensional=True,all_six_query_guards_unchanged=True,
        both_native_and_equal_dose_controls_required=True,
        write_free_stage_dry_run_jobs=len(captured),two_explicit_extra_dose_comparisons=True,
        no_new_query_quality_outcome_read=True,completed_utc=now()))
    print('R28 query adapter qualified; numerical placement/scoring/density functions preserved.',flush=True)


def stage():
    validate()
    immutable(REG,dict(status='registered',source=bind(Path(__file__)),qualification=bind(QUAL),
        source_registration=bind(experiment.MASTER),arms=ARMS,candidate_arms=['abrupt250','anneal250'],
        primary_query_method=PRIMARY,source_gate_and_query_gates_unchanged=True,
        same_query_pipeline_for_native_equal_dose_and_candidate_maps=True,registered_utc=now()))
    c=experiment.case(*experiment.CASES[0])
    job('r28-initial-source-admit',[PYTHON,'-m',MODULE+'.dimensional_annealing_evaluation','admit'],
        seconds=300,threads=2,memory=4,disk=.3,outputs=[BASE/'initial-source-admission.json'],
        dependencies=[c['source_report'],REG,QUAL],priority=35)
    print('R28 evaluation registered behind the frozen source gate.',flush=True)


if __name__=='__main__':
    {'qualify':qualify,'stage':stage,'admit':admit,'stage_case':stage_case,'place':place,
     'score':score,'readout':readout,'density_pair':density_pair,'transfer':transfer}[sys.argv[1]](*sys.argv[2:])
