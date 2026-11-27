"""Keep long CPU diagnostics from filling a ready GPU fit's future capacity.

The v5 controller, v6 phase bindings and enforcing scheduler are retained.
Only admission opportunities for non-fit CPU jobs bounded at >=1200s change.
Short diagnostics and canonical CPU fits retain their existing opportunities.
"""
from .common import *
from . import queue_phase_v5 as original
from .phase_spec_bindings_v2 import transitions, policy
from .memory_phases import memory_limit
import ast
import inspect
import sys

QUAL=ROOT/'reports/queue-phase-v7-qualification-v1.json'


def future_reservation(ready_gpu,running):
    eligible=[r for r in ready_gpu if r[2]['is_fit']]
    if not eligible:return None
    selected=min(eligible,key=lambda r:(r[0],r[1]))
    active=[r for r in running if r['spec']['gpu']]
    return dict(id=selected[1],memory=max(0,selected[2]['memory_gib']-sum(memory_limit(r) for r in active)),
                threads=max(0,selected[2]['threads']-sum(r['spec']['threads'] for r in active)))


def fits_with_future(job,used_memory,used_threads,launched_memory,launched_threads,
                     hold_gpu_memory,hold_gpu_threads,pending_cpu,cpu_launched,limits,future):
    if future and not job['is_fit'] and job['seconds']>=1200:
        hold_gpu_memory=max(hold_gpu_memory,future['memory'])
        hold_gpu_threads=max(hold_gpu_threads,future['threads'])
    return original.fits_cpu(job,used_memory,used_threads,launched_memory,launched_threads,
                             hold_gpu_memory,hold_gpu_threads,pending_cpu,cpu_launched,limits)


def adapted():
    tree=ast.parse(inspect.getsource(original.run));counts=[0,0,0]
    class Adapter(ast.NodeTransformer):
        def visit_Assign(self,node):
            self.generic_visit(node)
            if len(node.targets)==1 and isinstance(node.targets[0],ast.Name) and node.targets[0].id=='pending_gpu':
                counts[0]+=1
                return [node,ast.parse('future = future_reservation(ready_gpu, running)').body[0]]
            return node
        def visit_Call(self,node):
            self.generic_visit(node)
            if isinstance(node.func,ast.Name) and node.func.id=='fits_cpu':
                node.func.id='fits_with_future';node.args.append(ast.Name(id='future',ctx=ast.Load()));counts[1]+=1
            if isinstance(node.func,ast.Name) and node.func.id=='dict' and any(k.arg=='reserved_for_ready_gpu' for k in node.keywords):
                node.keywords.append(ast.keyword(arg='reserved_for_next_gpu_fit',value=ast.parse("future['id'] if future else None",mode='eval').body));counts[2]+=1
            return node
    tree=Adapter().visit(tree);assert counts==[1,1,1]
    namespace=dict(original.__dict__)
    namespace.update(future_reservation=future_reservation,fits_with_future=fits_with_future,
                     neural_transitions=transitions,umap_transition=lambda running:None,UMAP_POLICY=policy('umap'))
    exec(compile(ast.fix_missing_locations(tree),original.__file__,'exec'),namespace)
    return namespace['run']


def qualify():
    limits=dict(host_memory_job_aggregate_gib=102,cpu_threads_total_cap=24)
    future_job=(60,'nextfit',dict(id='nextfit',gpu=True,is_fit=True,memory_gib=38,threads=4,seconds=16000))
    active=dict(id='fixture-short-gpu-v7',spec=dict(gpu=True,memory_gib=10,threads=4))
    future=future_reservation([future_job],[active]);assert future==dict(id='nextfit',memory=28,threads=0)
    long=dict(id='density',gpu=False,is_fit=False,memory_gib=16,threads=8,seconds=2400)
    args=(74,8,0,0,0,0,None,False,limits)
    assert original.fits_cpu(long,*args)
    assert not fits_with_future(long,*args,future)
    assert fits_with_future(dict(long,seconds=600),*args,future)
    assert fits_with_future(dict(long,is_fit=True),*args,future)
    assert fits_with_future(long,38,8,0,0,0,0,None,False,limits,future)
    assert fits_with_future(long,*args,None)==original.fits_cpu(long,*args)
    assert future_reservation([],[]) is None
    assert future_reservation([(20,'score',dict(gpu=True,is_fit=False))],[]) is None
    assert future_reservation([future_job],[])['memory']==38
    larger=dict(id='fixture-large-gpu-v7',spec=dict(gpu=True,memory_gib=56,threads=4))
    assert future_reservation([future_job],[larger])['memory']==0
    adapted()
    phase=ROOT/'reports/phase-spec-binding-qualification-v2.json';assert read(phase)['status']=='passed'
    immutable(QUAL,dict(status='passed',long_cpu_diagnostic_cannot_consume_next_gpu_fit_capacity=True,
        existing_short_diagnostic_and_cpu_fit_behavior_retained=True,no_gpu_resource_double_count=True,
        no_future_fit_means_unchanged_behavior=True,only_already_ready_cutoff_and_budget_eligible_fits_considered=True,
        exact_three_controller_adapter_sites=True,controller_core=bind(original.__file__),
        phase_qualification=bind(phase),phase_core=bind(Path(__file__).with_name('phase_spec_bindings_v2.py')),
        enforcing_scheduler=bind(Path(__file__).with_name('scheduler_phase_v3.py')),
        source=bind(Path(__file__)),completed_utc=now()))


def run():
    q=read(QUAL);assert q['status']=='passed' and q['source']==bind(Path(__file__))
    for k in ['controller_core','phase_qualification','phase_core','enforcing_scheduler']:
        assert bind(q[k]['path'])==q[k]
    proof=read(q['phase_qualification']['path'])
    for binding in proof['policies'].values():assert bind(binding['path'])==binding
    adapted()()


if __name__=='__main__':
    {'qualify':qualify,'run':run}[sys.argv[1]]()
