"""R29 exact global density and independent-query evaluation, without refits."""
from .common import *
from . import density_transport_full as experiment
from . import query_multistart as starts
from . import query_multistart_v2 as repaired
from . import reference_query_extension_score_v2 as scorer
from . import dimensional_annealing_evaluation as existing
from . import reference_voxel_evaluation as inherited
from . import query_voxel_search as tile_pair
from .queue_phase_v11 import injected
from .stage_benchmarks import job
from .scheduler_phase_v3 import validate as validate_job
import copy
import numpy as np
import sys

REG=ROOT/'registrations/round29-density-transport-evaluation-v1.json'
QUAL=ROOT/'reports/density-transport-evaluation-qualification-v1.json'
BASE=ROOT/'reports/density-transport-evaluation'
PRIMARY=starts.PRIMARY
ARMS=['diffusion_radius','diffusion_uniform']
GATES=dict(minimum_density_gain=.01,minimum_density_paired_lower=0.,
    minimum_B15_mean_difference=-.001,minimum_all_six_query_lower=-.002,minimum_tile_B15_lower=-.002)


def case(arm):
    r=read(experiment.MASTER)
    if arm=='native':name=read(r['parent_fit']['path'])['name']
    else:assert arm in ARMS;name=r['names'][arm]
    key='support2m-ref1m-'+arm
    return dict(name=name,arm=arm,key=key,support=2,count=1000000,panel='heldout-1000000',
        fit=ROOT/'fits'/name/'fit.json',query_registration=ROOT/'registrations/density-transport-evaluation'/(key+'-query.json'))


def checks(record,tile_ci,density,thresholds):
    assert len(record['differences'])==len(record['ci95'])==len(tile_ci)==6
    estimate=density['estimates'][2];interval=density['interval95'][2]
    return dict(density_mean=estimate is not None and estimate>=thresholds['minimum_density_gain'],
        density_lower=interval is not None and interval[0] is not None and interval[0]>thresholds['minimum_density_paired_lower'],
        B15_mean=record['differences'][0]>=thresholds['minimum_B15_mean_difference'],
        **{f'query_budget_{j}_lower':record['ci95'][j][0]>=thresholds['minimum_all_six_query_lower'] for j in range(6)},
        tile_B15_lower=tile_ci[0][0]>=thresholds['minimum_tile_B15_lower'])


def validate():
    experiment.validate();repaired.validate();existing.admission.original.validate()
    q=read(QUAL);r=read(REG)
    assert q['status']=='passed' and q['source']==r['source']==bind(Path(__file__))
    assert r['qualification']==bind(QUAL) and r['full_source_registration']==bind(experiment.MASTER)
    for b in q['bound_sources']:assert bind(b['path'])==b


def validate_case(path):
    validate();r=read(path)
    assert r['evaluation_registration']==bind(REG) and r['qualification']==bind(repaired.core.QUAL)
    assert r['parent_fit']==bind(ROOT/'fits'/r['parent_name']/'fit.json')
    return r


def publish(path,value):
    repaired.publish(path,dict(value,density_transport_evaluation=bind(REG),density_transport_evaluation_qualification=bind(QUAL)))


def place(arm):
    validate();c=case(arm)
    f=injected(starts.place,paths=lambda n:('1m','r29-'+c['key'],c['query_registration'],BASE/(c['key']+'-gate.json')),
        validate=validate_case,task=repaired.task,write=publish)
    assert f.__code__ is starts.place.__code__;f(1000000)


def score(arm,method):
    validate();c=case(arm);validate_case(c['query_registration'])
    p=read(existing.placement(c,method));assert p['density_transport_evaluation']==bind(REG)
    assert p['implementation_admission']==bind(repaired.REG) and p['qualification']==bind(repaired.core.QUAL)
    def annotated(path,value):
        identity=dict(value['identity'],source_support_rows=2000000,fitted_reference_count=1000000,
            dimension=2,root_hierarchy_recipe='direct512METIS',training_rows_field_semantics='Fitted reference rows; actual coarse support is source_support_rows.')
        write(path,dict(value,identity=identity,source_support_rows=2000000,density_transport_evaluation=bind(REG),
            numerical_scorer_unchanged=True,score_adapter=bind(Path(__file__))))
    f=injected(scorer.run,write=annotated);assert f.__code__ is scorer.run.__code__
    f(c['query_registration'],c['name'],method)


def density(control,candidate,key):
    def lookup(support,count,arm):return case(control) if arm=='baseline' else dict(case(candidate),key=key)
    f=injected(inherited.density_pair,validate=validate,case=lookup,BASE=BASE,REG=REG,__file__=__file__)
    assert f.__code__ is inherited.density_pair.__code__;f(2,1000000,candidate)


def comparison(key,control,candidate):
    rp=ROOT/'registrations/density-transport-evaluation'/(key+'-recall.json');out=BASE/(key+'-recall.json')
    immutable(rp,dict(control=str(control),candidates={key:str(candidate)},output=str(out),master=bind(REG)))
    job('r29-'+key+'-compare',[PYTHON,'-m',MODULE+'.reference_comparison',rp],seconds=300,threads=2,memory=6,
        disk=.02,outputs=[out],dependencies=[rp,control,candidate],priority=35)
    return out


def readout(arm):
    validate();c=case(arm);native=case('native');cp=BASE/(arm+'-vs-native-recall.json');d=read(cp)
    assert d['control']==bind(inherited.score_path(native,PRIMARY)) and len(d['records'])==1
    record=d['records'][0];assert record['score']==bind(inherited.score_path(c,PRIMARY))
    groups=tile_pair.array(read(ROOT/'registrations/public-dev-metadata-v1.json')['datasets']['openalex-denseon']['groups'])
    tile=tile_pair.paired_tile(inherited.tile_path(native,PRIMARY),inherited.tile_path(c,PRIMARY),groups)
    dp=BASE/(arm+'-vs-native-density-comparison.json');density_result=read(dp)
    assert density_result['registration']==bind(REG)
    assert density_result['control']==bind(inherited.density_path(native)) and density_result['candidate']==bind(inherited.density_path(c))
    result=checks(record,tile['ci95'],density_result['paired'],read(REG)['gates'])
    immutable(BASE/(arm+'-gate.json'),dict(status='complete',registration=bind(REG),arm=arm,
        primary_candidate=arm=='diffusion_radius',gate_passed=all(result.values()),gate_components=result,
        comparison=bind(cp),primary_global=record,tile_comparison=tile,density_comparison=bind(dp),
        loading_and_source_coverage_identical=True,
        uncertainty='Pointwise public-development identity-family retrieval and IID-anchor density intervals; no adaptive-selection, optimizer-seed or dataset uncertainty claim.',
        source=bind(Path(__file__)),completed_utc=now()))
    print('R29 exact density/query gate',arm,result,flush=True)


def close():
    validate();r=read(BASE/'diffusion_radius-gate.json');control=read(BASE/'diffusion_uniform-gate.json')
    assert r['registration']==control['registration']==bind(REG)
    immutable(BASE/'transfer-admitted.json',dict(status='complete',registration=bind(REG),
        transfer_admitted=r['gate_passed'],primary_gate=bind(BASE/'diffusion_radius-gate.json'),
        diagnostic_control_gate=bind(BASE/'diffusion_uniform-gate.json'),
        uniform_control_cannot_trigger_transfer=True,
        plan='Only a passing primary permits a separately registered matched2M/4M-support by1M/4M-reference transfer, with the same uniform control and every metric. No automatic8M.',
        source=bind(Path(__file__)),completed_utc=now()))


def qualify():
    experiment.validate();existing.validate();source=read(experiment.OUT)
    assert source['independent_query_evaluation_admitted'] and all(source['source_screen_checks'].values())
    f=lambda:dict(differences=[-.001,0,0,0,0,0],ci95=[[-.002,.01] for _ in range(6)])
    t=[[-.002,.01] for _ in range(6)];d=dict(estimates=[.4,.41,.01],interval95=[[.3,.5],[.3,.5],[1e-9,.02]])
    assert all(checks(f(),t,d,GATES).values())
    failures=[]
    for j in range(6):
        r=f();r['ci95'][j][0]=-.0020001;assert not all(checks(r,t,d,GATES).values());failures.append(j)
    r=f();r['differences'][0]=-.0010001;assert not all(checks(r,t,d,GATES).values())
    for changed in [dict(d,estimates=[.4,.409,.009]),dict(d,estimates=[.4,None,None]),dict(d,interval95=[[.3,.5],[.3,.5],[0.,.02]])]:
        assert not all(checks(f(),t,changed,GATES).values())
    bad=copy.deepcopy(t);bad[0][0]=-.0020001;assert not all(checks(f(),bad,d,GATES).values())
    parent=read(case('native')['fit'])
    for arm in ARMS:
        fit=read(case(arm)['fit']);assert fit['reference_count']==1000000 and fit['dimension']==2
        for key in ['partition','query_source15']:assert fit[key]==parent[key]
        assert fit['native_reference_fit']==bind(case('native')['fit']) and fit['query_interactions'] is False
        assert not inherited.density_path(case(arm)).exists()
        assert not any(inherited.score_path(case(arm),m).exists() for m in experiment.METHODS)
    producers=existing.existing_outputs()
    for path in [inherited.score_path(case('native'),PRIMARY),inherited.tile_path(case('native'),PRIMARY)]:
        assert path.exists() or str(path) in producers
    for function in [starts.place,scorer.run,inherited.density_pair]:assert injected(function).__code__ is function.__code__
    immutable(QUAL,dict(status='passed',source=bind(Path(__file__)),
        bound_sources=[bind(m.__file__) for m in [experiment,starts,repaired,scorer,existing,inherited,tile_pair]],
        query_lower_guard_tested_each_budget=failures,inclusive_negative_noninferiority_boundary=True,
        strict_positive_density_lower_boundary=True,undefined_or_insufficient_density_rejected=True,
        source_anchors_and_partition_match_native=True,local_chart_not_used_by_query_kernels=True,
        existing_native_query_producers_verified=True,placement_scoring_density_code_objects_preserved=True,
        no_candidate_global_density_or_query_result_opened=True,completed_utc=now()))
    print('R29 density-first query gates qualified; all six query guards and native producers checked.',flush=True)


def stage():
    q=read(QUAL);assert q['status']=='passed' and q['source']==bind(Path(__file__))
    immutable(REG,dict(status='registered',source=bind(Path(__file__)),qualification=bind(QUAL),
        full_source_registration=bind(experiment.MASTER),full_source_outcome=bind(experiment.OUT),
        primary_candidate='diffusion_radius',control='diffusion_uniform',native=bind(case('native')['fit']),
        primary_query_method=PRIMARY,query_methods=starts.METHODS,gates=GATES,
        metric_scope='Exact global source15 retrieval on heldout1M references,4096 independently inserted public queries; global density uses the original8000source-eligible anchors and exact whole-reference source radii.',
        matched_control_contrasts='All six primary-query budgets and paired global density, source-weighted minus uniform-target diffusion; reported regardless of the primary gate.',
        advancement='Only source-weighted diffusion satisfying every density/query/tile guard versus native can admit the separately bound matched4M transfer. Uniform control cannot advance by itself. No8M.',
        cost='Original cold fit is shared. Source-radius preparation, transport, assembly, independent insertion and evaluation remain separate work components.',
        numerical_methods_unchanged=True,protected_roles_opened=False,registered_utc=now()))
    validate();producers=existing.existing_outputs();native=case('native');gate_outputs=[]
    for arm in ARMS:
        c=case(arm);existing.base_queries(c,producers);rp=c['query_registration']
        immutable(rp,dict(status='registered',parent_name=c['name'],parent_fit=bind(c['fit']),
            query_methods=starts.METHODS,primary_method=PRIMARY,baseline=starts.BASELINE,
            qualification=bind(repaired.core.QUAL),evaluation_registration=bind(REG),
            reference_count=1000000,source_support_rows=2000000,panel=c['panel'],source=bind(Path(__file__)),registered_utc=now()))
        prefix='r29-'+arm
        job(prefix+'-multi',[PYTHON,'-m',MODULE+'.density_transport_evaluation','place',arm],seconds=600,threads=4,
            memory=6,disk=.03,outputs=[existing.placement(c,m) for m in starts.METHODS],
            dependencies=[rp,QUAL,existing.placement(c,starts.BASELINE)],priority=38)
        for method in starts.METHODS:
            sp=inherited.score_path(c,method);tp=inherited.tile_path(c,method)
            job(prefix+'-'+method+'-score',[PYTHON,'-m',MODULE+'.density_transport_evaluation','score',arm,method],
                gpu=True,seconds=300,threads=4,memory=8,disk=.03,outputs=[sp],dependencies=[existing.placement(c,method),QUAL],priority=27)
            job(prefix+'-'+method+'-tile',[PYTHON,'-m',MODULE+'.tile_retrieval',sp],seconds=600,threads=4,memory=6,
                disk=.03,outputs=[tp],dependencies=[sp],priority=35)
            excess=ROOT/'reports/source-excess'/c['name']/(method+'.json')
            job(prefix+'-'+method+'-excess',[PYTHON,'-m',MODULE+'.source_excess',sp,excess],seconds=300,
                threads=2,memory=4,disk=.01,outputs=[excess],dependencies=[sp],priority=35)
        cp=comparison(arm+'-vs-native',inherited.score_path(native,PRIMARY),inherited.score_path(c,PRIMARY))
        comparison(arm+'-vs-own-line',inherited.score_path(c,starts.BASELINE),inherited.score_path(c,PRIMARY))
        comparison(arm+'-four-vs-two',inherited.score_path(c,starts.METHODS[0]),inherited.score_path(c,PRIMARY))
        key=arm+'-vs-native';dp=BASE/(key+'-density-comparison.json')
        job(prefix+'-density-compare',[PYTHON,'-m',MODULE+'.density_transport_evaluation','density','native',arm,key],
            seconds=600,threads=1,memory=3,disk=.01,outputs=[dp],
            dependencies=[REG,QUAL,inherited.density_path(native),inherited.density_path(c)],priority=35)
        output=BASE/(arm+'-gate.json');gate_outputs.append(output)
        job(prefix+'-readout',[PYTHON,'-m',MODULE+'.density_transport_evaluation','readout',arm],seconds=300,
            threads=2,memory=4,disk=.02,outputs=[output],dependencies=[cp,dp,
                inherited.tile_path(native,PRIMARY),inherited.tile_path(c,PRIMARY)],priority=35)
    a,b=case('diffusion_uniform'),case('diffusion_radius');key='source-vs-uniform'
    comparison(key,inherited.score_path(a,PRIMARY),inherited.score_path(b,PRIMARY))
    job('r29-source-vs-uniform-density',[PYTHON,'-m',MODULE+'.density_transport_evaluation','density',a['arm'],b['arm'],key],
        seconds=600,threads=1,memory=3,disk=.01,outputs=[BASE/(key+'-density-comparison.json')],
        dependencies=[REG,QUAL,inherited.density_path(a),inherited.density_path(b)],priority=35)
    job('r29-density-transfer-readout',[PYTHON,'-m',MODULE+'.density_transport_evaluation','close'],seconds=120,
        threads=1,memory=2,disk=.01,outputs=[BASE/'transfer-admitted.json'],dependencies=[REG,QUAL,*gate_outputs],priority=36)
    for path in (ROOT/'queue').glob('r29-*.json'):
        q=read(path);validate_job(read(q['job']['path']),read(ROOT/'campaign.json'))
    print('R29 exact global density and all-budget independent-query evaluation registered for both maps.',flush=True)


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
