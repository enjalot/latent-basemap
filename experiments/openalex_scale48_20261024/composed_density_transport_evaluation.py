"""Conditional R35 exact density and independent insertion evaluation."""
from .common import *
from . import composed_density_transport_full as experiment
from . import composed_density_transport_probe as probe
from . import density_transport_evaluation as original
from . import linear_density_flow_evaluation as controls
from .queue_phase_v11 import injected
from .stage_benchmarks import job
import numpy as np
import sys

REG=ROOT/'registrations/round35-composed-density-transport-evaluation-v1.json'
QUAL=ROOT/'reports/composed-density-transport-evaluation-qualification-v1.json'
BASE=ROOT/'reports/composed-density-transport-evaluation'
ARMS=experiment.ARMS
CANDIDATES=probe.CANDIDATES
PRIMARY=original.PRIMARY


def case(arm):
    if arm in ['native','heat_radius','heat_uniform','linear_radius','linear_uniform']:return controls.case(arm)
    assert arm in ARMS;name=experiment.NAMES[arm];key='support2m-ref1m-'+arm
    return dict(name=name,arm=arm,key=key,support=2,count=1000000,panel='heldout-1000000',
        fit=ROOT/'fits'/name/'fit.json',query_registration=ROOT/'registrations/composed-density-transport-evaluation'/(key+'-query.json'))


def matching(arm,kind):
    assert arm in ARMS and kind in ['heat','linear']
    return kind+('_radius' if arm.endswith('_radius') else '_uniform')


def validate():
    experiment.validate();original.validate();controls.validate();q=read(QUAL)
    assert q['status']=='passed' and q['source']==bind(Path(__file__))
    for b in q['bound_sources']:assert bind(b['path'])==b
    assert q['full_source_result']==bind(experiment.OUT) and q['assembled']==bind(experiment.ASSEMBLED)
    assert read(experiment.ASSEMBLED)['independent_query_evaluation_admitted']
    if REG.exists():
        r=read(REG);assert r['source']==bind(Path(__file__)) and r['qualification']==bind(QUAL)
        assert r['gates']==read(probe.INTENT)['query_gate']


def validate_case(path):
    validate();r=read(path)
    assert r['evaluation_registration']==bind(REG) and r['qualification']==bind(original.repaired.core.QUAL)
    assert r['parent_fit']==bind(ROOT/'fits'/r['parent_name']/'fit.json')
    return r


def publish(path,value):
    original.repaired.publish(path,dict(value,density_transport_evaluation=bind(REG),
        composed_density_evaluation_qualification=bind(QUAL),original_numeric_orchestration=bind(original.__file__)))


def place(arm):
    function=injected(original.place,validate=validate,case=case,BASE=BASE,
        validate_case=validate_case,publish=publish,__file__=__file__)
    assert function.__code__ is original.place.__code__;function(arm)


def score(arm,method):
    function=injected(original.score,validate=validate,case=case,validate_case=validate_case,REG=REG,__file__=__file__)
    assert function.__code__ is original.score.__code__;function(arm,method)


def density(control,candidate,key):
    function=injected(original.density,validate=validate,case=case,BASE=BASE,REG=REG,__file__=__file__)
    assert function.__code__ is original.density.__code__;function(control,candidate,key)


def checks(record,tile_ci,native_density,linear_density,total_ratio,median_ratio,source_passed,gates):
    def valid(pair,minimum,lower,strict):
        mean=pair['estimates'][2];ci=pair['interval95'][2]
        return mean is not None and mean>=minimum,ci is not None and ci[0] is not None and (ci[0]>lower if strict else ci[0]>=lower)
    native_mean,native_lower=valid(native_density,gates['minimum_exact_density_mean_gain_from_native'],
        gates['minimum_exact_density_gain_lower_from_native'],True)
    linear_mean,linear_lower=valid(linear_density,gates['minimum_exact_density_mean_difference_from_linear'],
        gates['minimum_exact_density_difference_lower_from_linear'],False)
    return dict(full_source_candidate_guard=bool(source_passed),native_density_mean=native_mean,native_density_lower=native_lower,
        matched_linear_density_mean=linear_mean,matched_linear_density_lower=linear_lower,
        native_B15_mean=record['differences'][0]>=gates['minimum_B15_mean_difference_from_native'],
        **{f'native_query_{j}_lower':record['ci95'][j][0]>=gates['minimum_all_six_query_budget_lower_from_native'] for j in range(6)},
        native_tile_B15_lower=tile_ci[0][0]>=gates['minimum_tile_B15_lower_from_native'],
        total_transport_CPU=total_ratio<=gates['maximum_total_transport_CPU_ratio_to_linear'],
        median_owner_transport_CPU=median_ratio<=gates['maximum_median_owner_transport_CPU_ratio_to_linear'])


def readout(arm):
    validate();c=case(arm);native=case('native');p=BASE/(arm+'-vs-native-recall.json');comparison=read(p)
    assert comparison['control']==bind(original.inherited.score_path(native,PRIMARY)) and len(comparison['records'])==1
    record=comparison['records'][0];assert record['score']==bind(original.inherited.score_path(c,PRIMARY))
    groups=original.tile_pair.array(read(ROOT/'registrations/public-dev-metadata-v1.json')['datasets']['openalex-denseon']['groups'])
    tile=original.tile_pair.paired_tile(original.inherited.tile_path(native,PRIMARY),original.inherited.tile_path(c,PRIMARY),groups)
    pairs={}
    for key,parent in [('native',native),('linear',case(matching(arm,'linear'))),('heat',case(matching(arm,'heat')))]:
        dp=BASE/(arm+'-vs-'+key+'-density-comparison.json');value=read(dp)
        assert value['registration']==bind(REG) and value['candidate']==bind(original.inherited.density_path(c))
        assert value['control']==bind(original.inherited.density_path(parent));pairs[key]=(dp,value['paired'])
    source=read(experiment.OUT);totals=source['transport_CPU_mean_repetition_totals'];index=probe.ARMS.index(arm)
    total=totals[arm]/totals['linear_radius'];median=float(np.median([v['CPU_means'][index]/v['CPU_means'][0] for v in source['owners']]))
    source_candidate=next((v for v in source['candidates'] if v['arm']==arm),None)
    source_passed=source_candidate is not None and source_candidate['source_gate_passed']
    result=checks(record,tile['ci95'],pairs['native'][1],pairs['linear'][1],total,median,source_passed,read(REG)['gates'])
    immutable(BASE/(arm+'-gate.json'),dict(status='complete',registration=bind(REG),arm=arm,
        candidate_can_authorize=arm in CANDIDATES,gate_passed=all(result.values()),gate_components=result,
        primary_global=record,tile_comparison=tile,comparison=bind(p),
        density_comparisons={k:bind(v[0]) for k,v in pairs.items()},total_transport_CPU_ratio=total,median_owner_transport_CPU_ratio=median,
        source_candidate=source_candidate,source_readout=bind(experiment.OUT),loading_and_source_coverage_identical=True,
        uncertainty='Pointwise public-development identity-family retrieval and IID-anchor density intervals; three same-host timing repetitions. No adaptive-selection, multiplicity, seed or dataset correction.',
        source=bind(Path(__file__)),completed_utc=now()))
    print('R35 independent query/density gate',arm,result,flush=True)


def close():
    validate();records=[read(BASE/(arm+'-gate.json')) for arm in ARMS]
    assert all(v['registration']==bind(REG) for v in records)
    passing=[v['arm'] for v in records if v['arm'] in CANDIDATES and v['gate_passed']]
    immutable(BASE/'transfer-admitted.json',dict(status='complete',registration=bind(REG),transfer_admitted=bool(passing),
        passing_candidates=passing,gates=[bind(BASE/(arm+'-gate.json')) for arm in ARMS],
        policy=read(probe.INTENT)['scale_policy'],uniform_control_cannot_authorize=True,all_four_maps_retained=True,completed_utc=now()))


def comparison(key,control,candidate):
    rp=ROOT/'registrations/composed-density-transport-evaluation'/(key+'-recall.json');out=BASE/(key+'-recall.json')
    immutable(rp,dict(control=str(control),candidates={key:str(candidate)},output=str(out),master=bind(REG)))
    job('r35-'+key+'-compare',[PYTHON,'-m',MODULE+'.reference_comparison',rp],seconds=300,threads=2,memory=6,disk=.01,
        outputs=[out],dependencies=[rp,control,candidate],priority=35)
    return out


def density_job(key,control,candidate):
    out=BASE/(key+'-density-comparison.json')
    job('r35-'+key+'-density',[PYTHON,'-m',MODULE+'.composed_density_transport_evaluation','density',control,candidate,key],
        seconds=600,threads=1,memory=3,disk=.01,outputs=[out],
        dependencies=[REG,QUAL,original.inherited.density_path(case(control)),original.inherited.density_path(case(candidate))],priority=35)
    return out


def stage():
    validate();gates=read(probe.INTENT)['query_gate']
    immutable(REG,dict(status='registered',source=bind(Path(__file__)),qualification=bind(QUAL),
        source_result=bind(experiment.OUT),source_registration=bind(experiment.MASTER),intent=bind(probe.INTENT),
        primary_candidate='composed_xyyx_radius',source_candidates=CANDIDATES,control_arms=[a for a in ARMS if a.endswith('_uniform')],
        primary_query_method=PRIMARY,reference_count=1000000,source_support_rows=2000000,gates=gates,
        primary_comparisons='All query guards versus native; exact density gain versus native and noninferiority versus matching linear flow; both total and median-owner CPU guards. Native, heat and linear comparisons retained.',registered_utc=now()))
    producers=original.existing.existing_outputs();gate_outputs=[]
    for arm in ARMS:
        c=case(arm);original.existing.base_queries(c,producers);rp=c['query_registration']
        immutable(rp,dict(status='registered',parent_name=c['name'],parent_fit=bind(c['fit']),
            query_methods=original.starts.METHODS,primary_method=PRIMARY,baseline=original.starts.BASELINE,
            qualification=bind(original.repaired.core.QUAL),evaluation_registration=bind(REG),
            reference_count=1000000,source_support_rows=2000000,panel=c['panel'],source=bind(Path(__file__)),registered_utc=now()))
        prefix='r35-'+arm
        job(prefix+'-multi',[PYTHON,'-m',MODULE+'.composed_density_transport_evaluation','place',arm],seconds=600,
            threads=4,memory=6,disk=.03,outputs=[original.existing.placement(c,m) for m in original.starts.METHODS],
            dependencies=[rp,QUAL,original.existing.placement(c,original.starts.BASELINE)],priority=38)
        for method in original.starts.METHODS:
            sp=original.inherited.score_path(c,method);tp=original.inherited.tile_path(c,method)
            job(prefix+'-'+method+'-score',[PYTHON,'-m',MODULE+'.composed_density_transport_evaluation','score',arm,method],gpu=True,
                seconds=300,threads=4,memory=8,disk=.03,outputs=[sp],dependencies=[original.existing.placement(c,method),QUAL],priority=27)
            job(prefix+'-'+method+'-tile',[PYTHON,'-m',MODULE+'.tile_retrieval',sp],seconds=600,threads=4,memory=6,disk=.03,
                outputs=[tp],dependencies=[sp],priority=35)
            ep=ROOT/'reports/source-excess'/c['name']/(method+'.json')
            job(prefix+'-'+method+'-excess',[PYTHON,'-m',MODULE+'.source_excess',sp,ep],seconds=300,threads=2,memory=4,disk=.01,
                outputs=[ep],dependencies=[sp],priority=35)
        dp=[];cp=None
        for key,parent in [('native','native'),('linear',matching(arm,'linear')),('heat',matching(arm,'heat'))]:
            result=comparison(arm+'-vs-'+key,original.inherited.score_path(case(parent),PRIMARY),original.inherited.score_path(c,PRIMARY))
            if key=='native':cp=result
            dp.append(density_job(arm+'-vs-'+key,parent,arm))
        comparison(arm+'-vs-own-line',original.inherited.score_path(c,original.starts.BASELINE),original.inherited.score_path(c,PRIMARY))
        comparison(arm+'-four-vs-two',original.inherited.score_path(c,original.starts.METHODS[0]),original.inherited.score_path(c,PRIMARY))
        out=BASE/(arm+'-gate.json');gate_outputs.append(out)
        job(prefix+'-readout',[PYTHON,'-m',MODULE+'.composed_density_transport_evaluation','readout',arm],seconds=300,threads=2,memory=4,disk=.02,
            outputs=[out],dependencies=[cp,*dp,original.inherited.tile_path(case('native'),PRIMARY),original.inherited.tile_path(c,PRIMARY)],priority=35)
    for order in ['xyyx','yxxy']:
        uniform='composed_'+order+'_uniform';radius='composed_'+order+'_radius';key=order+'-source-vs-uniform'
        comparison(key,original.inherited.score_path(case(uniform),PRIMARY),original.inherited.score_path(case(radius),PRIMARY))
        density_job(key,uniform,radius)
    job('r35-composed-density-transfer-readout',[PYTHON,'-m',MODULE+'.composed_density_transport_evaluation','close'],seconds=120,
        threads=1,memory=2,disk=.01,outputs=[BASE/'transfer-admitted.json'],dependencies=[REG,QUAL,*gate_outputs],priority=36)
    print('R35 four-map exact density and independent-query evaluation admitted.',flush=True)


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
