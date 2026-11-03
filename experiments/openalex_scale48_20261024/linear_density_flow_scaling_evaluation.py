"""Matched R32 density, query, cost guards and actual-support contrasts."""
from .common import *
from . import linear_density_flow_scaling as experiment
from . import linear_density_flow_evaluation as initial
from . import density_transport_scaling_evaluation as inherited
from .queue_phase_v11 import injected
from .stage_benchmarks import job
import types
import sys

REG=ROOT/'registrations/round32-linear-density-flow-scaling-evaluation-v1.json'
QUAL=ROOT/'reports/linear-density-flow-scaling-evaluation-qualification-v1.json'
BASE=experiment.REPORTS/'evaluation'
ARMS=experiment.ARMS
PRIMARY=initial.PRIMARY
existing=inherited.existing
starts=inherited.starts
paths=inherited.inherited


def case(support,count,arm):
    support,count=int(support),int(count)
    if (support,count)==(2,1000000):return initial.case(arm)
    if arm in ['native','heat_radius','heat_uniform']:
        return inherited.case(support,count,{'native':'native','heat_radius':'diffusion_radius','heat_uniform':'diffusion_uniform'}[arm])
    assert arm in ARMS;c=experiment.case(support,count);name=c['names'][arm];key=c['key']+'-'+arm
    return dict(c,name=name,arm=arm,key=key,fit=ROOT/'fits'/name/'fit.json',
        query_registration=ROOT/'registrations/linear-density-flow-scaling'/(key+'-query.json'))


def folder(support,count):return BASE/experiment.case(support,count)['key']
def staged(support,count):return folder(support,count)/'staged.json'


def validate():
    experiment.validate();initial.validate();inherited.validate();q=read(QUAL)
    assert q['status']=='passed' and q['source']==bind(Path(__file__))
    for b in q['bindings']:assert bind(b['path'])==b
    if REG.exists():
        r=read(REG);assert r['source']==bind(Path(__file__)) and r['qualification']==bind(QUAL)
        assert r['master']==bind(experiment.MASTER) and r['gates']==read(initial.REG)['gates']


def validate_case(path):
    validate();r=read(path)
    assert r['evaluation_registration']==bind(REG) and r['qualification']==bind(inherited.repaired.core.QUAL)
    assert r['parent_fit']==bind(ROOT/'fits'/r['parent_name']/'fit.json')
    return r


def publish(path,value):
    inherited.repaired.publish(path,dict(value,linear_density_flow_scaling_evaluation=bind(REG),
        linear_density_flow_scaling_qualification=bind(QUAL)))


def place(support,count,arm):
    function=injected(inherited.place,validate=validate,case=case,folder=folder,
        validate_case=validate_case,publish=publish,__file__=__file__)
    assert function.__code__ is inherited.place.__code__;function(support,count,arm)


def score(support,count,arm,method):
    function=injected(inherited.score,validate=validate,case=case,validate_case=validate_case,REG=REG,__file__=__file__)
    assert function.__code__ is inherited.score.__code__;function(support,count,arm,method)


def density(control_support,candidate_support,count,control_arm,candidate_arm,key,output_folder):
    function=injected(inherited.density,validate=validate,case=case,REG=REG,__file__=__file__)
    assert function.__code__ is inherited.density.__code__
    function(control_support,candidate_support,count,control_arm,candidate_arm,key,output_folder)


def compare(prefix,key,control,candidate,output_folder):
    rp=ROOT/'registrations/linear-density-flow-scaling'/(prefix+'-'+key+'-recall.json')
    output=Path(output_folder)/(key+'-recall.json')
    immutable(rp,dict(control=str(control),candidates={key:str(candidate)},output=str(output),master=bind(REG)))
    job('r32-scale-'+prefix+'-'+key+'-compare',[PYTHON,'-m',MODULE+'.reference_comparison',rp],
        seconds=300,threads=2,memory=6,disk=.02,outputs=[output],dependencies=[rp,control,candidate],priority=35)
    return output


def density_job(prefix,key,a,b,output_folder):
    output=Path(output_folder)/(key+'-density-comparison.json');assert a['count']==b['count']
    # Heat cases retain their inherited arm label; recover the R32 lookup label.
    convert=lambda arm:arm.replace('diffusion','heat')
    job('r32-scale-'+prefix+'-'+key+'-density',[PYTHON,'-m',MODULE+'.linear_density_flow_scaling_evaluation','density',
        a['support'],b['support'],a['count'],convert(a['arm']),convert(b['arm']),key,output_folder],
        seconds=600,threads=1,memory=3,disk=.01,outputs=[output],
        dependencies=[REG,QUAL,paths.density_path(a),paths.density_path(b)],priority=35)
    return output


def readout(support,count,arm):
    validate();c=experiment.case(support,count)
    source=types.SimpleNamespace(OUT=c['source_report'])
    def publication(path,value):
        immutable(path,dict(value,source_support_rows=c['support']*1000000,reference_count=c['count'],
            source_gate_descriptive_only=True,all_transferred_maps_retained=True))
    function=injected(initial.readout,validate=validate,case=lambda a:case(support,count,a),
        BASE=folder(support,count),REG=REG,experiment=source,immutable=publication,__file__=__file__)
    assert function.__code__ is initial.readout.__code__;function(arm)


def close(support,count):
    validate();d=folder(support,count);gates={a:read(d/(a+'-gate.json')) for a in ARMS}
    assert all(r['registration']==bind(REG) for r in gates.values())
    immutable(d/'complete.json',dict(status='complete',registration=bind(REG),
        source_support_rows=int(support)*1000000,reference_count=int(count),
        gate_results={a:gates[a]['gate_passed'] for a in ARMS},
        gate_reports={a:bind(d/(a+'-gate.json')) for a in ARMS},
        no_further_scale_admission=True,all_transferred_maps_retained=True,completed_utc=now()))


def stage(support,count):
    validate();support,count=int(support),int(count);assert (support,count) in experiment.CASES
    master=read(experiment.MASTER)
    immutable(REG,dict(status='registered',source=bind(Path(__file__)),qualification=bind(QUAL),
        master=bind(experiment.MASTER),initial_evaluation=bind(initial.REG),gates=read(initial.REG)['gates'],
        primary_method=PRIMARY,arms=ARMS,cases=[[s,n] for s,n in experiment.CASES],
        native_and_matching_heat_controls=True,all_transferred_maps_retained=True,
        uncertainty='Pointwise exploratory identity-family query intervals and IID-anchor density intervals. No adaptive-selection, optimizer-seed or dataset uncertainty correction.',
        registered_utc=master['registered_utc']))
    validate();d=folder(support,count);prefix=experiment.case(support,count)['key']
    producers=existing.existing_outputs();gates=[]
    for arm in ARMS:
        c=case(support,count,arm);f=read(c['fit']);parent=read(f['registration']['path'])
        assert f['reference_count']==count and f['dimension']==2
        assert parent['query_methods']==f['query_methods']==experiment.full.heat_full.METHODS
        existing.base_queries(c,producers);rp=c['query_registration'];key='r32-scale-'+c['key']
        immutable(rp,dict(status='registered',parent_name=c['name'],parent_fit=bind(c['fit']),
            query_methods=starts.METHODS,primary_method=PRIMARY,baseline=starts.BASELINE,
            qualification=bind(inherited.repaired.core.QUAL),evaluation_registration=bind(REG),
            reference_count=count,source_support_rows=support*1000000,panel=c['panel'],
            source=bind(Path(__file__)),registered_utc=master['registered_utc']))
        job(key+'-multi',[PYTHON,'-m',MODULE+'.linear_density_flow_scaling_evaluation','place',support,count,arm],
            seconds=600,threads=4,memory=6 if count==1000000 else 8,disk=.03,
            outputs=[existing.placement(c,m) for m in starts.METHODS],
            dependencies=[rp,QUAL,existing.placement(c,starts.BASELINE)],priority=38)
        for method in starts.METHODS:
            sp=paths.score_path(c,method);tp=paths.tile_path(c,method)
            job(key+'-'+method+'-score',[PYTHON,'-m',MODULE+'.linear_density_flow_scaling_evaluation','score',support,count,arm,method],
                gpu=True,seconds=300,threads=4,memory=8 if count==1000000 else 16,disk=.03,
                outputs=[sp],dependencies=[existing.placement(c,method),QUAL],priority=27)
            job(key+'-'+method+'-tile',[PYTHON,'-m',MODULE+'.tile_retrieval',sp],
                seconds=600,threads=4,memory=6 if count==1000000 else 12,disk=.03,
                outputs=[tp],dependencies=[sp],priority=35)
            ep=ROOT/'reports/source-excess'/c['name']/(method+'.json')
            job(key+'-'+method+'-excess',[PYTHON,'-m',MODULE+'.source_excess',sp,ep],seconds=300,
                threads=2,memory=4,disk=.01,outputs=[ep],dependencies=[sp],priority=35)
        control=case(support,count,arm.replace('linear','heat'));native=case(support,count,'native')
        cp=compare(prefix,arm+'-vs-heat',paths.score_path(control,PRIMARY),paths.score_path(c,PRIMARY),d)
        compare(prefix,arm+'-vs-native',paths.score_path(native,PRIMARY),paths.score_path(c,PRIMARY),d)
        compare(prefix,arm+'-vs-own-line',paths.score_path(c,starts.BASELINE),paths.score_path(c,PRIMARY),d)
        compare(prefix,arm+'-four-vs-two',paths.score_path(c,starts.METHODS[0]),paths.score_path(c,PRIMARY),d)
        dp=[density_job(prefix,arm+'-vs-'+label,a,c,d) for label,a in [('native',native),('heat',control)]]
        out=d/(arm+'-gate.json');gates.append(out)
        job(key+'-readout',[PYTHON,'-m',MODULE+'.linear_density_flow_scaling_evaluation','readout',support,count,arm],
            seconds=300,threads=2,memory=4,disk=.02,outputs=[out],
            dependencies=[cp,*dp,paths.tile_path(control,PRIMARY),paths.tile_path(c,PRIMARY)],priority=35)
    a,b=case(support,count,'linear_uniform'),case(support,count,'linear_radius')
    compare(prefix,'source-vs-uniform',paths.score_path(a,PRIMARY),paths.score_path(b,PRIMARY),d)
    density_job(prefix,'source-vs-uniform',a,b,d)
    job('r32-scale-'+prefix+'-close',[PYTHON,'-m',MODULE+'.linear_density_flow_scaling_evaluation','close',support,count],
        seconds=120,threads=1,memory=2,disk=.01,outputs=[d/'complete.json'],dependencies=[REG,QUAL,*gates],priority=36)
    if (support,count)==experiment.CASES[-1]:
        job('r32-scale-support-contrasts-stage',[PYTHON,'-m',MODULE+'.linear_density_flow_scaling_evaluation','support_pairs'],
            seconds=120,threads=1,memory=2,disk=.02,outputs=[BASE/'support-contrasts-staged.json'],
            dependencies=[staged(s,n) for s,n in experiment.CASES],priority=36)
    immutable(staged(support,count),dict(status='complete',registration=bind(REG),
        source_readout=bind(experiment.case(support,count)['source_report']),
        all_maps_admitted_regardless_of_transfer_source_results=True,completed_utc=now()))
    print('R32 matched evaluation staged',prefix,flush=True)


def support_pairs():
    validate();outputs=[]
    for count in [1000000,4000000]:
        for arm in ARMS:
            a,b=case(2,count,arm),case(4,count,arm);key=f'ref{count//1000000}m-'+arm
            outputs.append(compare('support-effect',key,paths.score_path(a,PRIMARY),paths.score_path(b,PRIMARY),BASE))
            outputs.append(density_job('support-effect',key,a,b,BASE))
    immutable(BASE/'support-contrasts-staged.json',dict(status='complete',registration=bind(REG),
        outputs=list(map(str,outputs)),native_and_heat_contrasts_reuse_existing_R29=True,completed_utc=now()))


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
