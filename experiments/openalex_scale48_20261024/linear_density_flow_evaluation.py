"""R32 exact-density and independent-query guards against native and matched heat."""
from .common import *
from . import linear_density_flow_full as experiment
from . import linear_density_flow_probe as probe
from . import density_transport_evaluation as original
from .queue_phase_v11 import injected
from .stage_benchmarks import job
from .scheduler_phase_v3 import validate as validate_job
import copy
import sys

REG=ROOT/'registrations/round32-linear-density-flow-evaluation-v1.json'
QUAL=ROOT/'reports/linear-density-flow-evaluation-qualification-v1.json'
BASE=ROOT/'reports/linear-density-flow-evaluation'
ARMS=experiment.ARMS
PRIMARY=original.PRIMARY


def case(arm):
    if arm in ['native','heat_radius','heat_uniform']:
        return original.case({'native':'native','heat_radius':'diffusion_radius','heat_uniform':'diffusion_uniform'}[arm])
    assert arm in ARMS;name=experiment.NAMES[arm];key='support2m-ref1m-'+arm
    return dict(name=name,arm=arm,key=key,support=2,count=1000000,panel='heldout-1000000',
        fit=ROOT/'fits'/name/'fit.json',query_registration=ROOT/'registrations/linear-density-flow-evaluation'/(key+'-query.json'))


def validate():
    experiment.validate();original.validate();q=read(QUAL)
    assert q['status']=='passed' and q['source']==bind(Path(__file__))
    for b in q['bound_sources']:assert bind(b['path'])==b
    assert q['full_source_result']==bind(experiment.OUT) and q['assembled']==bind(experiment.ASSEMBLED)
    if REG.exists():
        r=read(REG);assert r['source']==bind(Path(__file__)) and r['qualification']==bind(QUAL)
        assert r['gates']==read(probe.INTENT)['prospective_full_query_gate']


def validate_case(path):
    validate();r=read(path)
    assert r['evaluation_registration']==bind(REG) and r['qualification']==bind(original.repaired.core.QUAL)
    assert r['parent_fit']==bind(ROOT/'fits'/r['parent_name']/'fit.json')
    return r


def publish(path,value):
    original.repaired.publish(path,dict(value,density_transport_evaluation=bind(REG),
        linear_density_flow_evaluation_qualification=bind(QUAL),original_numeric_orchestration=bind(original.__file__)))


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


def checks(record,tile_ci,native_density,heat_density,cpu_ratio,gates):
    def valid(pair,minimum,lower,strict):
        mean=pair['estimates'][2];ci=pair['interval95'][2]
        return mean is not None and mean>=minimum,ci is not None and ci[0] is not None and (ci[0]>lower if strict else ci[0]>=lower)
    native_mean,native_lower=valid(native_density,gates['minimum_density_gain_vs_native'],gates['minimum_density_gain_vs_native_lower'],True)
    heat_mean,heat_lower=valid(heat_density,gates['minimum_density_difference_vs_heat'],gates['minimum_density_difference_vs_heat_lower'],False)
    return dict(native_density_mean=native_mean,native_density_lower=native_lower,
        matched_heat_density_mean=heat_mean,matched_heat_density_lower=heat_lower,
        matched_heat_B15_mean=record['differences'][0]>=gates['minimum_B15_difference_vs_heat'],
        **{f'matched_heat_query_{j}_lower':record['ci95'][j][0]>=gates['minimum_all_six_query_lower_vs_heat'] for j in range(6)},
        matched_heat_tile_B15_lower=tile_ci[0][0]>=gates['minimum_tile_B15_lower_vs_heat'],
        flow_CPU_ratio=cpu_ratio<=gates['maximum_total_flow_CPU_ratio_to_heat'])


def readout(arm):
    validate();c=case(arm);control=case(arm.replace('linear','heat'));p=BASE/(arm+'-vs-heat-recall.json');comparison=read(p)
    assert comparison['control']==bind(original.inherited.score_path(control,PRIMARY)) and len(comparison['records'])==1
    record=comparison['records'][0];assert record['score']==bind(original.inherited.score_path(c,PRIMARY))
    groups=original.tile_pair.array(read(ROOT/'registrations/public-dev-metadata-v1.json')['datasets']['openalex-denseon']['groups'])
    tile=original.tile_pair.paired_tile(original.inherited.tile_path(control,PRIMARY),original.inherited.tile_path(c,PRIMARY),groups)
    pairs={}
    for key,parent in [('native',case('native')),('heat',control)]:
        dp=BASE/(arm+'-vs-'+key+'-density-comparison.json');value=read(dp)
        assert value['registration']==bind(REG) and value['candidate']==bind(original.inherited.density_path(c))
        assert value['control']==bind(original.inherited.density_path(parent));pairs[key]=(dp,value['paired'])
    source=read(experiment.OUT);totals=source['flow_CPU_mean_repetition_totals']
    ratio=totals[arm]/totals[arm.replace('linear','heat')]
    result=checks(record,tile['ci95'],pairs['native'][1],pairs['heat'][1],ratio,read(REG)['gates'])
    immutable(BASE/(arm+'-gate.json'),dict(status='complete',registration=bind(REG),arm=arm,
        primary_candidate=arm=='linear_radius',gate_passed=all(result.values()),gate_components=result,
        primary_global=record,tile_comparison=tile,comparison=bind(p),
        density_comparisons={k:bind(v[0]) for k,v in pairs.items()},matched_heat_flow_CPU_ratio=ratio,
        source_readout=bind(experiment.OUT),loading_and_source_coverage_identical=True,
        uncertainty='Pointwise public-development identity-family retrieval and IID-anchor density intervals; timing is three same-host repetitions. No selection, optimizer-seed or dataset uncertainty correction.',
        source=bind(Path(__file__)),completed_utc=now()))
    print('R32 exact density/query gate',arm,result,flush=True)


def close():
    validate();a=read(BASE/'linear_radius-gate.json');b=read(BASE/'linear_uniform-gate.json')
    assert a['registration']==b['registration']==bind(REG)
    immutable(BASE/'transfer-admitted.json',dict(status='complete',registration=bind(REG),transfer_admitted=a['gate_passed'],
        primary_gate=bind(BASE/'linear_radius-gate.json'),control_gate=bind(BASE/'linear_uniform-gate.json'),
        policy=read(probe.INTENT)['prospective_scale_policy'],uniform_control_cannot_authorize=True,completed_utc=now()))


def comparison(key,control,candidate):
    rp=ROOT/'registrations/linear-density-flow-evaluation'/(key+'-recall.json');out=BASE/(key+'-recall.json')
    immutable(rp,dict(control=str(control),candidates={key:str(candidate)},output=str(out),master=bind(REG)))
    job('r32-'+key+'-compare',[PYTHON,'-m',MODULE+'.reference_comparison',rp],seconds=300,threads=2,memory=6,disk=.01,
        outputs=[out],dependencies=[rp,control,candidate],priority=35)
    return out


def density_job(key,control,candidate):
    out=BASE/(key+'-density-comparison.json')
    job('r32-'+key+'-density',[PYTHON,'-m',MODULE+'.linear_density_flow_evaluation','density',control,candidate,key],
        seconds=600,threads=1,memory=3,disk=.01,outputs=[out],
        dependencies=[REG,QUAL,original.inherited.density_path(case(control)),original.inherited.density_path(case(candidate))],priority=35)
    return out


def stage():
    validate();q=read(QUAL);gates=read(probe.INTENT)['prospective_full_query_gate']
    immutable(REG,dict(status='registered',source=bind(Path(__file__)),qualification=bind(QUAL),
        source_result=bind(experiment.OUT),source_registration=bind(experiment.MASTER),intent=bind(probe.INTENT),
        primary_candidate='linear_radius',control='linear_uniform',primary_query_method=PRIMARY,
        reference_count=1000000,source_support_rows=2000000,gates=gates,
        primary_comparisons='Independent-query budgets and density versus matching heat target; exact density gain versus native. Both new targets retained.',registered_utc=now()))
    producers=original.existing.existing_outputs();gate_outputs=[]
    for arm in ARMS:
        c=case(arm);original.existing.base_queries(c,producers);rp=c['query_registration']
        immutable(rp,dict(status='registered',parent_name=c['name'],parent_fit=bind(c['fit']),
            query_methods=original.starts.METHODS,primary_method=PRIMARY,baseline=original.starts.BASELINE,
            qualification=bind(original.repaired.core.QUAL),evaluation_registration=bind(REG),
            reference_count=1000000,source_support_rows=2000000,panel=c['panel'],source=bind(Path(__file__)),registered_utc=now()))
        prefix='r32-'+arm
        job(prefix+'-multi',[PYTHON,'-m',MODULE+'.linear_density_flow_evaluation','place',arm],seconds=600,
            threads=4,memory=6,disk=.03,outputs=[original.existing.placement(c,m) for m in original.starts.METHODS],
            dependencies=[rp,QUAL,original.existing.placement(c,original.starts.BASELINE)],priority=38)
        for method in original.starts.METHODS:
            sp=original.inherited.score_path(c,method);tp=original.inherited.tile_path(c,method)
            job(prefix+'-'+method+'-score',[PYTHON,'-m',MODULE+'.linear_density_flow_evaluation','score',arm,method],gpu=True,
                seconds=300,threads=4,memory=8,disk=.03,outputs=[sp],dependencies=[original.existing.placement(c,method),QUAL],priority=27)
            job(prefix+'-'+method+'-tile',[PYTHON,'-m',MODULE+'.tile_retrieval',sp],seconds=600,threads=4,memory=6,disk=.03,
                outputs=[tp],dependencies=[sp],priority=35)
            ep=ROOT/'reports/source-excess'/c['name']/(method+'.json')
            job(prefix+'-'+method+'-excess',[PYTHON,'-m',MODULE+'.source_excess',sp,ep],seconds=300,threads=2,memory=4,disk=.01,
                outputs=[ep],dependencies=[sp],priority=35)
        heat=arm.replace('linear','heat');cp=comparison(arm+'-vs-heat',original.inherited.score_path(case(heat),PRIMARY),original.inherited.score_path(c,PRIMARY))
        comparison(arm+'-vs-native',original.inherited.score_path(case('native'),PRIMARY),original.inherited.score_path(c,PRIMARY))
        comparison(arm+'-vs-own-line',original.inherited.score_path(c,original.starts.BASELINE),original.inherited.score_path(c,PRIMARY))
        comparison(arm+'-four-vs-two',original.inherited.score_path(c,original.starts.METHODS[0]),original.inherited.score_path(c,PRIMARY))
        dp=[density_job(arm+'-vs-'+key,parent,arm) for key,parent in [('native','native'),('heat',heat)]]
        out=BASE/(arm+'-gate.json');gate_outputs.append(out)
        job(prefix+'-readout',[PYTHON,'-m',MODULE+'.linear_density_flow_evaluation','readout',arm],seconds=300,threads=2,memory=4,disk=.02,
            outputs=[out],dependencies=[cp,*dp,original.inherited.tile_path(case(heat),PRIMARY),original.inherited.tile_path(c,PRIMARY)],priority=35)
    comparison('source-vs-uniform',original.inherited.score_path(case('linear_uniform'),PRIMARY),original.inherited.score_path(case('linear_radius'),PRIMARY))
    density_job('source-vs-uniform','linear_uniform','linear_radius')
    job('r32-linear-density-transfer-readout',[PYTHON,'-m',MODULE+'.linear_density_flow_evaluation','close'],seconds=120,
        threads=1,memory=2,disk=.01,outputs=[BASE/'transfer-admitted.json'],dependencies=[REG,QUAL,*gate_outputs],priority=36)
    print('R32 exact density and query evaluation staged with native and matched heat controls.',flush=True)


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
