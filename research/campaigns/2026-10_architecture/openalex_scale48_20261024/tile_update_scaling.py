"""Matched R5 owner episodes at 2M/4M references; unchanged update kernels."""
from .common import *
from . import tile_update_data as data
from . import tile_update_fit as fitting
from . import tile_update_repair_v2 as restricted
from . import tile_update_score as scoring
from . import tile_update_readout_v2 as readout
from .stage_benchmarks import job
from .scheduler_phase_v3 import validate as validate_job
from .queue_phase_v11 import injected
import ast
import copy
import inspect
import numpy as np
import sys

MASTER=ROOT/'registrations/tile-update-reference-scaling-v1.json'
QUAL=ROOT/'reports/tile-update-reference-scaling-qualification-v1.json'
ORIGINAL=ROOT/'registrations/round05-tile-updates-v1.json'
MANIFEST=ROOT/'data/tile-updates/complete.json'
REPAIR_QUAL=ROOT/'reports/tile-update-repair-qualification-v2.json'
CASES=[2000000,4000000]


def case(n):
    n=int(n);assert n in CASES
    names={2000000:'reference2m-projection-N2-fixed512-cold1000-s42',
        4000000:'reference4m-N2-fixed512-cold1000-s42'}
    next_names={2000000:'reference4m-N2-fixed512-cold1000-s42',
        4000000:'reference8m-N2-fixed512-cold1000-s42'}
    parent=ROOT/'fits'/names[n]/'fit.json';next_fit=ROOT/'fits'/next_names[n]/'fit.json'
    return dict(count=n,root=ROOT/'tile-update-scaling'/f'{n//1000000}m',
        parent=parent,next_partition=Path(read(next_fit)['partition']['path']))


def selection():
    m=read(MANIFEST)
    return dict(representatives=[m['representative_cells'][k] for k in ['q25','q50','q90']],
        neighboring_batch=m['neighboring_batch'],cells=sorted(read(b['path'])['cell'] for b in m['episodes']))


def prepare_tree(n):
    """Five reference-prefix constants, one next-prefix constant, frozen cells.

    The heldout-role prefix remains exactly 1M. Geometry, source distances,
    neighbors, microchart placement, truth and query hashing are untouched.
    """
    selected=selection();tree=ast.parse(inspect.getsource(data.prepare));counts=dict(base=0,next=0,selection=0,text=0)
    selection_names={'eligible','ordered','representatives','center','dist','neighbors4','cells'}
    class Rewrite(ast.NodeTransformer):
        def visit_Assign(self,node):
            name=node.targets[0].id if len(node.targets)==1 and isinstance(node.targets[0],ast.Name) else None
            if name=='heldowner':
                assert ast.unparse(node.value)=="np.load(held['owner']['path'])[:1000000]"
                return node
            if name in selection_names:
                counts['selection']+=1
                if name=='representatives':value=selected['representatives']
                elif name=='neighbors4':value=selected['neighboring_batch']
                elif name=='cells':value=selected['cells']
                else:return None
                return ast.copy_location(ast.Assign(targets=node.targets,value=ast.parse(repr(value),mode='eval').body),node)
            return self.generic_visit(node)
        def visit_Constant(self,node):
            if type(node.value) is int and node.value==1000000:
                counts['base']+=1;return ast.copy_location(ast.Constant(n),node)
            if type(node.value) is int and node.value==2000000:
                counts['next']+=1;return ast.copy_location(ast.Constant(2*n),node)
            if isinstance(node.value,str) and node.value.startswith('Only this owner:all1M-prefix'):
                counts['text']+=1
                return ast.copy_location(ast.Constant(f'Only this owner: all {n}-prefix references plus the first 10% additional owner members from the next {n} projection rows. FFR uses this local episode population, not the global map.'),node)
            if node.value=='Source population quantiles andcentroid distance only;no quality outcomes used.':
                counts['text']+=1
                return ast.copy_location(ast.Constant('Fixed six owners chosen by the original 1M population/centroid rule; no owner reselection at larger counts.'),node)
            return node
    result=Rewrite().visit(tree)
    assert counts==dict(base=5,next=1,selection=7,text=2),counts
    return ast.fix_missing_locations(result),counts


def validate():
    q=read(QUAL);r=read(MASTER)
    assert q['status']=='passed' and q['source']==r['source']==bind(Path(__file__))
    assert r['qualification']==bind(QUAL)
    for b in q['bound_sources']:assert bind(b['path'])==b
    for key in ['original_registration','original_episodes','original_readout']:
        assert bind(r[key]['path'])==r[key]


def qualify():
    q=read(REPAIR_QUAL);assert q['status']=='passed' and q['source']==bind(restricted.__file__)
    for k in ['occupancy','trust']:assert bind(q[k]['path'])==q[k]
    selected=selection();assert selected['cells']==[63,109,304,305,306,371]
    m=read(MANIFEST);teacher=read(read(read(ORIGINAL)['parent_fit'])['partition']['path'])['original_teacher']
    held=read(read(ORIGINAL)['heldout_partition']);assert held['original_teacher']==teacher
    # Verify all ordered prefixes and the full source membership before any
    # larger-episode source vectors or quality results are read.
    checks=[]
    for n in CASES:
        c=case(n);f=read(c['parent']);p=read(f['partition']['path']);p2=read(c['next_partition'])
        assert f['reference_count']==n and f['panel']==f'projection-{n}' and not f['query_interactions']
        assert p['original_teacher']==p2['original_teacher']==teacher
        for a in ['owner','ids','lower','upper']:
            for part in [p,p2]:assert bind(part[a]['path'])==part[a]
        own=np.load(p['owner']['path'],mmap_mode='r');nxt=np.load(p2['owner']['path'],mmap_mode='r')
        ids=np.load(p['ids']['path'],mmap_mode='r');nextids=np.load(p2['ids']['path'],mmap_mode='r')
        np.testing.assert_array_equal(own[:n],nxt[:n]);np.testing.assert_array_equal(ids[:n],nextids[:n])
        for a in ['lower','upper']:np.testing.assert_array_equal(np.load(p[a]['path']),np.load(p2[a]['path']))
        pop=np.bincount(own[:n]);future=np.bincount(nxt[n:2*n]);required=np.ceil(.1*pop).astype(int)
        assert np.all(future[selected['cells']]>=required[selected['cells']])
        tree,counts=prepare_tree(n)
        held_assign=[x for x in ast.walk(tree) if isinstance(x,ast.Assign) and any(isinstance(v,ast.Name) and v.id=='heldowner' for v in x.targets)]
        assert len(held_assign)==1 and '1000000' in ast.unparse(held_assign[0])
        for episode in m['episodes']:
            old=read(episode['path']);b=old['arrays']['query_rows'];assert bind(b['path'])==b
            assert len(np.load(b['path']))==128
        checks.append(dict(reference_count=n,old_counts={str(cell):int(pop[cell]) for cell in selected['cells']},
            incoming_counts={str(cell):int(required[cell]) for cell in selected['cells']},
            exact_prefix_owner_id_bounds_replay=True,heldout_role_unchanged=True,ast_changes=counts))
    kernels=[data.neighbors,data.grams,data.micro,fitting.task,fitting.save,fitting.run,
        fitting.timings,restricted.run,scoring.insert,scoring.run,readout.run]
    assert all(injected(f).__code__ is f.__code__ for f in kernels)
    immutable(QUAL,dict(status='passed',source=bind(Path(__file__)),
        bound_sources=[bind(m.__file__) for m in [data,fitting,restricted,scoring,readout]]+
            [bind(REPAIR_QUAL),bind(Path(__file__).with_name('reference_core.py')),
             bind(REPO/'experiments/openalex_windows_20261024/joint_bh_core.py')],
        checks=checks,unchanged_kernel_code_objects=[f.__module__+'.'+f.__name__ for f in kernels],
        source_vectors_or_larger_episode_quality_opened=False,completed_utc=now()))
    print('Fixed-owner 2M/4M prefixes, heldout role and unchanged update/scoring kernels qualified.',flush=True)


def publish(n,path,value):
    c=case(n);path=Path(path);v=dict(value,scaling_registration=bind(MASTER),
        scaling_adapter=bind(Path(__file__)),global_reference_prefix_count=n,
        coarse_source_support_rows=2000000)
    if path.name=='round05-tile-update-readout-v2.json':
        v.pop('previous_failed_readout',None);v.pop('correction',None)
        v['readout_implementation_note']='Reuse the corrected public identity-family readout; no new failed readout occurred for this scale.'
    write(path,v)


def execute(action,n):
    n=int(n);validate();c=case(n);root=c['root']
    output=lambda path,value:publish(n,path,value)
    save=injected(fitting.save,ROOT=root,write=output)
    if action=='prepare':
        tree,_=prepare_tree(n);namespace=dict(data.__dict__,ROOT=root,write=output)
        exec(compile(tree,__file__,'exec'),namespace);namespace['prepare']()
        # Enforce identical selected public query rows across scales.
        base={read(b['path'])['cell']:read(b['path']) for b in read(MANIFEST)['episodes']}
        for b in read(root/'data/tile-updates/complete.json')['episodes']:
            e=read(b['path']);prior=base[e['cell']]
            for key in ['query_rows','query_ids']:
                np.testing.assert_array_equal(np.load(e['arrays'][key]['path']),np.load(prior['arrays'][key]['path']))
    elif action=='cpu':injected(fitting.run,ROOT=root,save=save,write=output)()
    elif action=='gpu':injected(restricted.run,ROOT=root,save=save,write=output)()
    elif action=='timings':injected(fitting.timings,ROOT=root,write=output)()
    elif action=='score':injected(scoring.run,ROOT=root,write=output)()
    else:
        assert action=='readout'
        def binding(path):
            path=Path(path)
            if path==root/'jobs/r05-tile-update-readout/receipt.json':return bind(ROOT/'jobs/r05-tile-update-readout/receipt.json')
            return bind(path)
        injected(readout.run,ROOT=root,write=output,bind=binding)()


def stage():
    q=read(QUAL);assert q['status']=='passed' and q['source']==bind(Path(__file__))
    prior=read(ORIGINAL);selection_info=selection()
    immutable(MASTER,dict(status='registered',source=bind(Path(__file__)),qualification=bind(QUAL),
        original_registration=bind(ORIGINAL),original_episodes=bind(MANIFEST),
        original_readout=bind(ROOT/'reports/round05-tile-update-readout-v2.json'),
        reference_counts=[1000000,*CASES],new_counts=CASES,coarse_source_support_rows=2000000,
        fixed_selection=selection_info,update_arms=prior['arms'],unusual_idea=prior['unusual_idea'],
        question='How do local refresh quality, density, movement, payload and measured cost change in the same owners as a fixed-support reference population grows?',
        axes='Hold coarse support, original owners, 128 heldout query IDs per owner, 10% arrival fraction and update schedules fixed. Change nested projection prefix to2M/4M; parent reference coordinates are separately refitted at each scale. No pure cardinality or equal-compute causal claim.',
        evaluation='All four arms, six local budgets, paired identity-family intervals, old/new fitted diagnostics, same-stratum density and payload retained at every scale. No quality gate or owner reselection. Local FFR denominator grows with episode population.',
        compute='Fixed250/1000 CPU iterations or512 GPU updates. Report iterations, 32768 stochastic anchors divided by local population, full-tile candidate interactions, load/fit times and batch replay separately. Concurrent CPU/GPU environments are not isolated latency benchmarks.',
        scaling='Per-owner descriptive adjacent-scale log slopes on positive compute/payload quantities, with actual episode sizes; no power-law claim from three nonindependent scales. Quality remains bounded raw differences.',
        resource_policy='Per scale:600s four-thread8GiB preparation;600s four-thread6GiB CPU fit;300s two-thread6GiB GPU fit;300s CPU timing;300s scoring;120s readout. Queue caps and fit cutoff unchanged. No new global map fit.',
        no_global_benchmark_claim=True,protected_roles_opened=False,registered_utc=now()))
    outputs=[]
    for n in CASES:
        c=case(n);root=c['root'];rp=root/'registrations/round05-tile-updates-v1.json'
        immutable(rp,dict(prior,parent_fit=str(c['parent']),two_million_partition=str(c['next_partition']),
            selection='Reuse the frozen six original1M owners at all scales.',
            incoming=f'All old{n} projection-prefix members plus firstceil(.1*old_count) members of the next{n} prefix with the sameowner.',
            two_million_partition_legacy_key_semantics='The next doubled projection-prefix partition, not necessarily2M.',
            scaling_registration=bind(MASTER),reference_count=n,registered_utc=now()))
        immutable(root/'reports/tile-update-repair-qualification-v2.json',read(REPAIR_QUAL))
        base=root/'data/tile-updates/complete.json';cpu=root/'reports/tile-update-cpu-fits-v1.json'
        gpu=root/'reports/tile-update-restricted-fits-v1.json';timing=root/'reports/tile-update-single-batch-timing-v1.json'
        score=root/'reports/tile-update-score-index-v1.json';result=root/'reports/round05-tile-update-readout-v2.json'
        py='/data/latent-basemap/sandbox/hier-relayout-20261017/env/bin/python'
        specs=[('prepare',PYTHON,600,4,8,False,False,.5,[base],[rp,c['parent'],c['next_partition']]),
            ('cpu',py,600,4,6,False,True,.03,[cpu],[base]),
            ('gpu',PYTHON,300,2,6,True,True,.03,[gpu],[base]),
            ('timings',py,300,4,6,False,True,.02,[timing],[cpu]),
            ('score',PYTHON,300,4,6,False,False,.08,[score],[cpu,gpu]),
            ('readout',PYTHON,120,2,4,False,False,.02,[result],[score,timing])]
        for action,python,seconds,threads,memory,isgpu,isfit,disk,out,deps in specs:
            ident=f'tile-update-scale-{n//1000000}m-'+action
            job(ident,[python,'-m',MODULE+'.tile_update_scaling',action,str(n)],gpu=isgpu,fit=isfit,
                seconds=seconds,threads=threads,memory=memory,disk=disk,outputs=out,
                dependencies=[MASTER,QUAL,*deps],priority=85 if action=='prepare' else 86)
            validate_job(read(ROOT/'specs'/(ident+'.job.json')),read(ROOT/'campaign.json'))
        outputs.append(result)
    immutable(ROOT/'reports/tile-update-reference-scaling-staged-v1.json',dict(status='complete',
        registration=bind(MASTER),future_readouts=list(map(str,outputs)),completed_utc=now()))
    print('Two bounded local update ladders queued; same six owners and query identities.',flush=True)


if __name__=='__main__':
    if sys.argv[1] in ['qualify','stage']:globals()[sys.argv[1]]()
    else:execute(sys.argv[1],sys.argv[2])
