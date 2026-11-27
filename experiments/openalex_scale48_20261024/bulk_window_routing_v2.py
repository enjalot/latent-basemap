"""Accept omitted empty children on existing leaf-node metadata; keep R31 rules."""
from .common import *
from . import bulk_window_routing as original
from .queue_phase_v11 import injected
from .stage_benchmarks import job
from .scheduler_phase_v3 import validate as validate_job
import types
import numpy as np
import sys

QUAL=ROOT/'reports/bulk-window-leaf-schema-qualification-v2.json'
REG=ROOT/'registrations/bulk-window-leaf-schema-admission-v2.json'
FAILED='r31-support2m-ref1m-route'


def tree_state(nodes,populations):
    normalized=[]
    for node in nodes:
        if 'children' not in node:
            assert node.get('leaf_owner') is not None
            normalized.append(dict(node,children=[]))
        else:normalized.append(dict(node))
    return original.core.tree_state(normalized,populations)


def adapted_route():
    core=types.SimpleNamespace(**dict(original.core.__dict__,tree_state=tree_state))
    def publish(path,value):
        immutable(path,dict(value,leaf_metadata_adapter=bind(Path(__file__)),
            leaf_metadata_qualification=bind(QUAL),leaf_metadata_admission=bind(REG)))
    return injected(original.route,core=core,immutable=publish)


def job_hook(identifier,argv,**kwargs):
    argv=list(argv)
    if argv[2]==MODULE+'.bulk_window_routing' and argv[3]=='route':
        argv[2]=MODULE+'.bulk_window_routing_v2'
        kwargs['dependencies']=[*kwargs['dependencies'],REG,QUAL]
    return job(identifier,argv,**kwargs)


def qualify():
    original.validate();missing=[]
    for support,count in original.CASES:
        c=original.case(support,count);f=read(c['fit']);p=read(f['partition']['path'])
        nodes=p['geometry']['nodes'];owners=original.inputs.array(p['owner'])[:count];pop=np.bincount(owners,minlength=512)
        before=original.core.tree_state(nodes,pop);after=tree_state(nodes,pop)
        absent=[i for i,n in enumerate(nodes) if 'children' not in n]
        assert len(absent)==512 and all(nodes[i]['leaf_owner'] is not None for i in absent)
        for key in before:
            if key=='nodes':continue
            np.testing.assert_array_equal(before[key],after[key])
        for a,b in zip(nodes,after['nodes']):
            assert {k:v for k,v in b.items() if k in a}==a
            assert not (set(b)-set(a)-{'children'})
        missing.append(dict(case=c['key'],omitted_empty_leaf_children=len(absent),
            original_partition=f['partition'],identical_tree_intervals_parents_populations=True))
    rng=np.random.default_rng(31026);nodes=original.qualification.fixture(8)
    omitted=[{k:v for k,v in n.items() if k!='children' or n['children']} for n in nodes]
    pop=rng.integers(16,64,8);before=original.core.tree_state(nodes,pop);after=tree_state(omitted,pop)
    lower=np.c_[np.arange(8)/8,np.zeros(8)];upper=lower+[.125,1.]
    for _ in range(64):
        anchors=rng.integers(0,8,15);owner=int(anchors[0]);query=(lower[owner]+upper[owner])/2
        first=original.core.route(before,anchors,owner,query,lower,upper,pop.sum()/8)
        second=original.core.route(after,anchors,owner,query,lower,upper,pop.sum()/8)
        assert original.qualification.normalized(first)==original.qualification.normalized(second)
    bad=[dict(n) for n in nodes];del bad[0]['children']
    try:tree_state(bad,pop)
    except AssertionError:pass
    else:raise AssertionError('An omitted non-leaf children field was accepted')
    assert adapted_route().__code__ is original.route.__code__
    receipt=read(ROOT/'jobs'/FAILED/'receipt.json');assert receipt['status']=='failed'
    c=original.case(2,1000000);assert not c['routes'].exists() and not (c['folder']/'routing').exists()
    captured=[]
    def capture(identifier,argv,**kwargs):
        spec=dict(id=identifier,argv=list(map(str,argv)),gpu=kwargs.get('gpu',False),is_fit=kwargs.get('fit',False),
            seconds=kwargs['seconds'],threads=kwargs['threads'],memory_gib=kwargs['memory'],disk_gib=kwargs['disk'],
            expected_outputs=list(map(str,kwargs['outputs'])),env=kwargs.get('env',{}))
        validate_job(spec,read(ROOT/'campaign.json'));captured.append((spec,kwargs['dependencies']))
    hook=injected(job_hook,job=capture)
    spec=read(ROOT/'specs'/(FAILED+'.job.json'));item=read(ROOT/'queue'/(FAILED+'.json'))
    hook(FAILED+'-v2',spec['argv'],seconds=spec['seconds'],threads=spec['threads'],memory=spec['memory_gib'],disk=spec['disk_gib'],
        outputs=spec['expected_outputs'],dependencies=item['dependencies'],priority=item['priority'])
    fixed=captured[0][0];assert fixed['argv'][2]==MODULE+'.bulk_window_routing_v2'
    assert fixed['argv'][:2]+fixed['argv'][3:]==spec['argv'][:2]+spec['argv'][3:]
    for key in ['seconds','threads','memory_gib','disk_gib','expected_outputs']:assert fixed[key]==spec[key]
    immutable(QUAL,dict(status='passed',source=bind(Path(__file__)),producer=bind(original.__file__),
        core=bind(original.core.__file__),original_qualification=bind(original.QUAL),
        master=bind(original.MASTER),actual_hierarchies=missing,synthetic_equivalent_schema_cases=64,
        nonleaf_missing_children_rejected=True,only_missing_leaf_children_filled_with_empty_list=True,
        all_marking_cost_cover_tie_gate_and_score_functions_unchanged=True,
        route_code_object_preserved=True,failed_attempt_before_any_saved_routing_or_truth=True,
        successor_resources_outputs_and_arguments_except_adapter_module_preserved=True,
        no_actual_new_routing_quality_outcome_opened=True,completed_utc=now()))
    print('R31 leaf metadata adapter qualified on four actual hierarchies and64 synthetic policies.',flush=True)


def validate():
    original.validate();q=read(QUAL)
    assert q['status']=='passed' and q['source']==bind(Path(__file__))
    for key in ['producer','core','original_qualification','master']:assert bind(q[key]['path'])==q[key]
    assert read(REG)['qualification']==bind(QUAL)


def route(support,count):validate();adapted_route()(support,count)


def stage(support,count):validate();injected(original.stage,job=job_hook)(support,count)


def admit():
    original.validate();q=read(QUAL);assert q['status']=='passed' and q['source']==bind(Path(__file__))
    immutable(REG,dict(status='admitted',source=bind(Path(__file__)),qualification=bind(QUAL),
        original_master=bind(original.MASTER),failed_attempt=bind(ROOT/'jobs'/FAILED/'receipt.json'),
        correction='Only normalize absent leaf children to an empty list in an in-memory copy; original hierarchy bytes, geometry, owners, parameters, gates, resource caps and numerical route/scoring functions stay unchanged.',registered_utc=now()))
    successor=FAILED+'-v2';item=read(ROOT/'queue'/(FAILED+'.json'));spec=read(item['job']['path'])
    immutable(ROOT/'queue-cancelled'/(FAILED+'.json'),dict(successor=successor,admission=bind(REG),
        reason='Existing leaf metadata omits empty children; original attempt failed before any saved route or evaluation.',cancelled_utc=now()))
    job_hook(successor,spec['argv'],seconds=spec['seconds'],threads=spec['threads'],memory=spec['memory_gib'],
        disk=spec['disk_gib'],outputs=spec['expected_outputs'],dependencies=item['dependencies'],priority=item['priority'],env=spec['env'])
    print('R31 first routing successor admitted; use this adapter for conditional stages.',flush=True)


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
