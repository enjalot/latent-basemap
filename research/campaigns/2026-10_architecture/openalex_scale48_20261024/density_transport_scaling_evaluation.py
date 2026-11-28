"""All-budget evaluation and support contrasts for the conditional R29 transfer."""
from .common import *
from . import density_transport_scaling as experiment
from . import density_transport_evaluation as original
from . import query_multistart as starts
from . import query_multistart_v2 as repaired
from . import reference_query_extension_score_v2 as scorer
from . import dimensional_annealing_evaluation as existing
from . import reference_voxel_evaluation as inherited
from .queue_phase_v11 import injected
from .stage_benchmarks import job
import numpy as np
import sys

REG=ROOT/'registrations/round29-density-transport-scaling-evaluation-v1.json'
QUAL=ROOT/'reports/density-transport-scaling-evaluation-qualification-v1.json'
BASE=experiment.REPORTS/'evaluation'
PRIMARY=starts.PRIMARY
ARMS=experiment.ARMS


def case(support,count,arm):
    c=experiment.case(support,count);assert arm in ['native',*ARMS]
    name=c['cold'] if arm=='native' else c['names'][arm]
    key=c['key']+'-'+arm
    return dict(c,name=name,arm=arm,key=key,fit=ROOT/'fits'/name/'fit.json',
        query_registration=ROOT/'registrations/density-transport-scaling'/(key+'-query.json'))


def folder(support,count):return BASE/experiment.case(support,count)['key']
def staged(support,count):return folder(support,count)/'staged.json'


def validate():
    experiment.validate();q=read(QUAL)
    assert q['status']=='passed' and q['source']==bind(Path(__file__))
    for b in q['bound_sources']:assert bind(b['path'])==b
    if REG.exists():
        r=read(REG);assert r['source']==bind(Path(__file__)) and r['qualification']==bind(QUAL)
        assert r['master']==bind(experiment.MASTER) and r['gates']==read(original.REG)['gates']


def validate_case(path):
    validate();r=read(path)
    assert r['evaluation_registration']==bind(REG) and r['qualification']==bind(repaired.core.QUAL)
    assert r['parent_fit']==bind(ROOT/'fits'/r['parent_name']/'fit.json')
    return r


def publish(path,value):
    repaired.publish(path,dict(value,density_transport_scaling_evaluation=bind(REG),
        density_transport_scaling_qualification=bind(QUAL)))


def place(support,count,arm):
    validate();c=case(support,count,arm)
    f=injected(starts.place,paths=lambda n:(c['key'],'r29-scale-'+c['key'],c['query_registration'],
        folder(support,count)/(arm+'-gate.json')),validate=validate_case,task=repaired.task,write=publish)
    assert f.__code__ is starts.place.__code__;f(c['count'])


def score(support,count,arm,method):
    validate();c=case(support,count,arm);validate_case(c['query_registration'])
    p=read(existing.placement(c,method));assert p['registration']==bind(c['query_registration'])
    assert p['implementation_admission']==bind(repaired.REG) and p['qualification']==bind(repaired.core.QUAL)
    def annotated(path,value):
        identity=dict(value['identity'],source_support_rows=c['support']*1000000,fitted_reference_count=c['count'],
            dimension=2,root_hierarchy_recipe='direct512METIS',
            training_rows_field_semantics='Fitted reference rows; actual coarse support is source_support_rows.')
        write(path,dict(value,identity=identity,source_support_rows=c['support']*1000000,
            density_transport_scaling_evaluation=bind(REG),numerical_scorer_unchanged=True,score_adapter=bind(Path(__file__))))
    f=injected(scorer.run,write=annotated);assert f.__code__ is scorer.run.__code__
    f(c['query_registration'],c['name'],method)


def density(control_support,candidate_support,count,control_arm,candidate_arm,key,output_folder):
    validate();a=case(control_support,count,control_arm);b=case(candidate_support,count,candidate_arm)
    def lookup(s,n,arm):return a if arm=='baseline' else dict(b,key=key)
    f=injected(inherited.density_pair,validate=validate,case=lookup,BASE=Path(output_folder),REG=REG,__file__=__file__)
    assert f.__code__ is inherited.density_pair.__code__;f(int(candidate_support),int(count),candidate_arm)


def compare(prefix,key,control,candidate,output_folder):
    rp=ROOT/'registrations/density-transport-scaling'/(prefix+'-'+key+'-recall.json')
    output=Path(output_folder)/(key+'-recall.json')
    immutable(rp,dict(control=str(control),candidates={key:str(candidate)},output=str(output),master=bind(REG)))
    job('r29-scale-'+prefix+'-'+key+'-compare',[PYTHON,'-m',MODULE+'.reference_comparison',rp],
        seconds=300,threads=2,memory=6,disk=.02,outputs=[output],dependencies=[rp,control,candidate],priority=35)
    return output


def density_job(prefix,key,a,b,output_folder):
    output=Path(output_folder)/(key+'-density-comparison.json')
    assert a['count']==b['count']
    job('r29-scale-'+prefix+'-'+key+'-density',[PYTHON,'-m',MODULE+'.density_transport_scaling_evaluation','density',
        a['support'],b['support'],a['count'],a['arm'],b['arm'],key,output_folder],
        seconds=600,threads=1,memory=3,disk=.01,outputs=[output],
        dependencies=[REG,QUAL,inherited.density_path(a),inherited.density_path(b)],priority=35)
    return output


def readout(support,count,arm):
    validate()
    f=injected(original.readout,validate=validate,case=lambda a:case(support,count,a),
        BASE=folder(support,count),REG=REG,__file__=__file__)
    assert f.__code__ is original.readout.__code__;f(arm)


def close(support,count):
    validate();d=folder(support,count);gates={a:read(d/(a+'-gate.json')) for a in ARMS}
    assert all(r['registration']==bind(REG) for r in gates.values())
    immutable(d/'complete.json',dict(status='complete',registration=bind(REG),
        support_rows=int(support)*1000000,reference_rows=int(count),
        gate_results={a:gates[a]['gate_passed'] for a in ARMS},
        gate_reports={a:bind(d/(a+'-gate.json')) for a in ARMS},
        no_further_scale_admission=True,all_transferred_maps_retained=True,completed_utc=now()))


def stage(support,count):
    validate();support,count=int(support),int(count);assert (support,count) in experiment.CASES
    master=read(experiment.MASTER)
    immutable(REG,dict(status='registered',source=bind(Path(__file__)),qualification=bind(QUAL),master=bind(experiment.MASTER),
        initial_evaluation=bind(original.REG),gates=read(original.REG)['gates'],
        primary_method=PRIMARY,arms=ARMS,cases=experiment.CASES,
        support_contrasts='All three arms at both reference populations; exact global density and all six four-start retrieval budgets.',
        uncertainty='Pointwise exploratory public-development intervals, conditional on each fixed map; no adaptive-selection, optimizer-seed or dataset uncertainty claim.',
        no_new_gate_or_8m_admission=True,registered_utc=master['registered_utc']))
    validate();producers=existing.existing_outputs();d=folder(support,count);prefix=experiment.case(support,count)['key']
    for arm in ['native',*ARMS]:
        c=case(support,count,arm);f=read(c['fit']);assert f['reference_count']==count and f['dimension']==2
        existing.base_queries(c,producers);rp=c['query_registration']
        immutable(rp,dict(status='registered',parent_name=c['name'],parent_fit=bind(c['fit']),
            query_methods=starts.METHODS,primary_method=PRIMARY,baseline=starts.BASELINE,
            qualification=bind(repaired.core.QUAL),evaluation_registration=bind(REG),
            reference_count=count,source_support_rows=support*1000000,panel=c['panel'],
            source=bind(Path(__file__)),registered_utc=now()))
        key='r29-scale-'+c['key']
        existing.ensure_job(producers,key+'-multi',[PYTHON,'-m',MODULE+'.density_transport_scaling_evaluation','place',support,count,arm],
            seconds=600,threads=4,memory=6,disk=.03,outputs=[existing.placement(c,m) for m in starts.METHODS],
            dependencies=[rp,QUAL,existing.placement(c,starts.BASELINE)],priority=38)
        for method in starts.METHODS:
            sp=inherited.score_path(c,method);tp=inherited.tile_path(c,method)
            existing.ensure_job(producers,key+'-'+method+'-score',[PYTHON,'-m',MODULE+'.density_transport_scaling_evaluation','score',support,count,arm,method],
                gpu=True,seconds=300,threads=4,memory=8 if count==1000000 else 16,disk=.03,
                outputs=[sp],dependencies=[existing.placement(c,method),QUAL],priority=27)
            existing.ensure_job(producers,key+'-'+method+'-tile',[PYTHON,'-m',MODULE+'.tile_retrieval',sp],
                seconds=600,threads=4,memory=6 if count==1000000 else 12,disk=.03,outputs=[tp],dependencies=[sp],priority=35)
            ep=ROOT/'reports/source-excess'/c['name']/(method+'.json')
            existing.ensure_job(producers,key+'-'+method+'-excess',[PYTHON,'-m',MODULE+'.source_excess',sp,ep],
                seconds=300,threads=2,memory=4,disk=.01,outputs=[ep],dependencies=[sp],priority=35)
    native=case(support,count,'native');gates=[]
    for arm in ARMS:
        c=case(support,count,arm)
        cp=compare(prefix,arm+'-vs-native',inherited.score_path(native,PRIMARY),inherited.score_path(c,PRIMARY),d)
        compare(prefix,arm+'-vs-own-line',inherited.score_path(c,starts.BASELINE),inherited.score_path(c,PRIMARY),d)
        compare(prefix,arm+'-four-vs-two',inherited.score_path(c,starts.METHODS[0]),inherited.score_path(c,PRIMARY),d)
        dp=density_job(prefix,arm+'-vs-native',native,c,d);output=d/(arm+'-gate.json');gates.append(output)
        job('r29-scale-'+prefix+'-'+arm+'-readout',[PYTHON,'-m',MODULE+'.density_transport_scaling_evaluation','readout',support,count,arm],
            seconds=300,threads=2,memory=4,disk=.02,outputs=[output],
            dependencies=[cp,dp,inherited.tile_path(native,PRIMARY),inherited.tile_path(c,PRIMARY)],priority=35)
    a,b=case(support,count,'diffusion_uniform'),case(support,count,'diffusion_radius')
    compare(prefix,'source-vs-uniform',inherited.score_path(a,PRIMARY),inherited.score_path(b,PRIMARY),d)
    density_job(prefix,'source-vs-uniform',a,b,d)
    job('r29-scale-'+prefix+'-close',[PYTHON,'-m',MODULE+'.density_transport_scaling_evaluation','close',support,count],
        seconds=120,threads=1,memory=2,disk=.01,outputs=[d/'complete.json'],dependencies=[REG,QUAL,*gates],priority=36)
    if (support,count)==experiment.CASES[-1]:
        job('r29-scale-support-contrasts-stage',[PYTHON,'-m',MODULE+'.density_transport_scaling_evaluation','support_pairs'],
            seconds=120,threads=1,memory=2,disk=.02,outputs=[BASE/'support-contrasts-staged.json'],
            dependencies=[staged(s,n) for s,n in experiment.CASES],priority=36)
    immutable(staged(support,count),dict(status='complete',registration=bind(REG),source_report=bind(experiment.case(support,count)['source_report']),
        all_maps_admitted_regardless_of_transfer_source_results=True,completed_utc=now()))
    print('R29 matched evaluation staged',prefix,flush=True)


def support_pairs():
    validate();outputs=[]
    for count in [1000000,4000000]:
        for arm in ['native',*ARMS]:
            a,b=case(2,count,arm),case(4,count,arm);key=f'ref{count//1000000}m-'+arm
            outputs.append(compare('support-effect',key,inherited.score_path(a,PRIMARY),inherited.score_path(b,PRIMARY),BASE))
            outputs.append(density_job('support-effect',key,a,b,BASE))
    immutable(BASE/'support-contrasts-staged.json',dict(status='complete',registration=bind(REG),outputs=list(map(str,outputs)),completed_utc=now()))


def qualify():
    original.validate();q=read(experiment.QUAL);assert q['status']=='passed' and q['source']==bind(experiment.__file__)
    witnesses=[]
    for support,count in experiment.CASES:
        native=case(support,count,'native');f=read(native['fit']);p=read(f['partition']['path'])
        assert f['reference_count']==count and f['reference_role']==('ref_heldout' if count==1000000 else 'proj_8m')
        assert f['panel']==native['panel'] and p['query_offset']==count
        assert not staged(support,count).exists()
        for arm in ARMS:
            c=case(support,count,arm);assert c['panel']==native['panel'] and c['count']==count and c['support']==support
            assert c['name']==experiment.case(support,count)['names'][arm]
        witnesses.append(dict(support_rows=support*1000000,reference_rows=count,panel=native['panel'],
            native_fit=bind(native['fit']),reuse_existing_native_outputs=True,
            score_memory_gib=8 if count==1000000 else 16,tile_memory_gib=6 if count==1000000 else 12))
    for function in [starts.place,scorer.run,inherited.density_pair,original.readout]:
        assert injected(function).__code__ is function.__code__
    immutable(QUAL,dict(status='passed',source=bind(Path(__file__)),scaling_qualification=bind(experiment.QUAL),
        bound_sources=[bind(m.__file__) for m in [experiment,original,starts,repaired,scorer,existing,inherited]],
        cases=witnesses,gates=read(original.REG)['gates'],unchanged_gate_boundary_qualification=bind(original.QUAL),
        placement_scoring_density_and_gate_code_objects_unchanged=True,
        all_three_arms_retained_in_both_support_contrasts=True,unavailable_native_outputs_use_same_qualified_four_start_rule=True,
        no_transfer_fit_or_query_result_opened=True,completed_utc=now()))
    print('R29 matched evaluation qualified: unchanged numerical kernels, gates and three native role bindings.',flush=True)


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
