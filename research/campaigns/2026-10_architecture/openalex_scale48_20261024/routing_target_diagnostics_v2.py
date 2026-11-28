"""Supply the unchanged anchor-target metadata to frozen R51/R52 diagnostics."""
from .common import *
from . import optional_tree_routing as optional
from . import stacking_routing as stacking
from . import hierarchical_backoff_routing as prior
from .queue_phase_v11 import injected
from .stage_benchmarks import job
from .scheduler_phase_v3 import validate as validate_job
from types import SimpleNamespace
import ast
import inspect
import shutil
import sys
import numpy as np

QUAL=ROOT/'reports/routing-target-diagnostics-qualification-v2.json'
REG=ROOT/'registrations/routing-target-diagnostics-v2.json'
EXPERIMENTS={'r51':optional,'r52':stacking}


def adapted(experiment,support,count,publisher=None):
    assert not hasattr(experiment.core,'TARGETS')
    target_core=SimpleNamespace(**experiment.core.__dict__,TARGETS={a:12 for a in experiment.ARMS})
    namespace=SimpleNamespace(**{**experiment.__dict__,'core':target_core})
    routine=experiment.diagnostic_routine(support,count)
    assert routine.__code__ is experiment.previous_diagnostics.run.__code__
    original_publish=routine.__globals__['immutable']
    def publish(path,value):
        value=dict(value,anchor_target_adapter=bind(__file__),anchor_target_qualification=bind(QUAL),
            anchor_target_semantics='The unchanged source-coverage target is12 training anchors for every policy. This supplies reporting metadata; no rank, recall, inverse budget, loading, source distance or gate computation changes.')
        return (publisher or original_publish)(path,value)
    return injected(routine,experiment=namespace,immutable=publish)


def qualification():
    for experiment in EXPERIMENTS.values():experiment.validate()
    # The missing name is read exactly once and flows only to two metadata
    # fields. The qualified numerical function object is reused without edits.
    tree=ast.parse(inspect.getsource(prior.previous_diagnostics.run));function=tree.body[0]
    assignments=[n for n in ast.walk(function) if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='target' for t in n.targets)]
    assert len(assignments)==1
    assert ast.unparse(assignments[0].value)=="experiment.core.TARGETS.get(arm, 12 if arm == 'bulk12_coalesced' else None)"
    uses=[n for n in ast.walk(function) if isinstance(n,ast.Name) and isinstance(n.ctx,ast.Load) and n.id=='target']
    assert len(uses)==2
    keywords=[n for n in ast.walk(function) if isinstance(n,ast.keyword) and any(v is u for v in ast.walk(n.value) for u in uses)]
    assert {n.arg for n in keywords}=={'anchor_target','target_attainment_fraction'}
    route_tree=ast.parse(inspect.getsource(prior.core.route))
    target=[n for n in ast.walk(route_tree) if isinstance(n,ast.keyword) and n.arg=='target_met']
    assert len(target)==1 and ast.unparse(target[0].value)=='count >= 12'
    assert set(prior.core.TARGETS.values())=={12}
    paths=[]
    for experiment in EXPERIMENTS.values():
        routine=adapted(experiment,2,1000000,publisher=lambda p,v:None)
        assert routine.__code__ is experiment.previous_diagnostics.run.__code__
        proxy=routine.__globals__['experiment'];assert proxy.core.TARGETS==dict.fromkeys(experiment.ARMS,12)
        for key,value in experiment.core.__dict__.items():assert getattr(proxy.core,key) is value
        paths.extend([experiment.__file__,experiment.core.__file__,experiment.QUAL,experiment.MASTER])
    # Replay all existing R50 target labels/attainment against their actual
    # bound boolean arrays; numerical arrays are read, never recomputed/changed.
    c=prior.case(2,1000000);d=read(c['diagnostics']);routes=read(c['routes']);checks=0
    for row in d['records']:
        values=prior.inputs.array(routes['arms'][row['arm']]['target_met'])
        assert row['anchor_target']==12 and row['target_attainment_fraction']==float(values.mean());checks+=1
    immutable(QUAL,dict(status='passed',source=bind(__file__),dependencies=[bind(p) for p in paths],
        original_diagnostic=bind(prior.previous_diagnostics.__file__),original_route_core=bind(prior.core.__file__),
        existing_target_receipt=bind(c['diagnostics']),existing_routes=bind(c['routes']),
        static_target_reads=1,metadata_only_target_uses=2,unchanged_numerical_function_bytecode=True,
        original12_anchor_target_expression_verified=True,all_core_objects_preserved=True,
        original_actual_target_metadata_replays=checks,no_score_or_gate_changes=True,completed_utc=now()))
    print('R51/R52 diagnostic metadata adapter qualified; numerical function unchanged.',flush=True)


def validate():
    q=read(QUAL);assert q['status']=='passed' and q['source']==bind(__file__)
    for b in [*q['dependencies'],q['original_diagnostic'],q['original_route_core']]:assert bind(b['path'])==b


def admit():
    validate()
    immutable(REG,dict(status='registered',source=bind(__file__),qualification=bind(QUAL),
        scope='Only frozen R51/R52 supplemental diagnostics. Restore the inherited12-anchor metadata declaration through a namespace proxy; original numeric function, routing, scoring, gates and existing failed cost remain unchanged.',registered_utc=now()))
    for key,experiment in EXPERIMENTS.items():
        for support,count in experiment.CASES:
            c=experiment.case(support,count)
            if not c['registration'].exists() or c['diagnostics'].exists():continue
            oldid=key+'-'+c['key']+'-diagnostics';oldjob=ROOT/'jobs'/oldid;cancel=ROOT/'queue-cancelled'/(oldid+'.json')
            if (oldjob/'receipt.json').exists():assert read(oldjob/'receipt.json')['status']=='failed'
            elif (oldjob/'state.json').exists():assert read(oldjob/'state.json')['status']=='deferred'
            if not cancel.exists():immutable(cancel,dict(status='superseded',qualification=bind(QUAL),reason='Unchanged12-anchor reporting metadata supplied by qualified namespace adapter.',registered_utc=now()))
            partial=c['folder']/'diagnostics'
            if partial.exists():
                archive=ROOT/'failed-attempts'/oldid/'diagnostics';assert not archive.exists()
                files=[dict(relative=str(p.relative_to(partial)),binding=bind(p)) for p in partial.rglob('*') if p.is_file()]
                archive.parent.mkdir(parents=True,exist_ok=True);shutil.move(str(partial),archive)
                for rec in files:assert sha(archive/rec['relative'])==rec['binding']['sha256']
                immutable(archive.parent/'partial-output-preservation.json',dict(status='preserved',files=files,failed_job=bind(oldjob/'receipt.json'),completed_utc=now()))
            identifier=oldid+'-target-v2'
            if (ROOT/'specs'/(identifier+'.job.json')).exists():continue
            job(identifier,[PYTHON,'-m',MODULE+'.routing_target_diagnostics_v2','run',key,support,count],
                seconds=300,threads=2,memory=6,disk=.04,outputs=[c['diagnostics']],
                dependencies=[REG,QUAL,c['scores'],c['routes']],priority=39)
    print('Supplemental diagnostic replacements admitted.',flush=True)


def run(key,support,count):
    validate();experiment=EXPERIMENTS[key];experiment.validate();adapted(experiment,int(support),int(count))(support,count)


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
