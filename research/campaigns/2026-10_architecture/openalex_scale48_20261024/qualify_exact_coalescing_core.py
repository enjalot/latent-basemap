"""Independent exhaustive covering oracle before R54 source feasibility."""
from .common import *
from . import exact_coalescing_core as core
from . import exact_coalescing_feasibility as experiment
from .scheduler_phase_v3 import validate as validate_job
from unittest.mock import patch
from itertools import product
import numpy as np
import time


def fixture(shape,populations):
    nodes=[];masks=[];parent=[];tin=[];tout=[];leaf_nodes=[]
    def build(item,up):
        node=len(nodes);nodes.append(dict(children=[]));masks.append(0);parent.append(up);tin.append(node);tout.append(-1)
        if item is None:
            leaf=len(leaf_nodes);leaf_nodes.append(node);masks[node]=1<<leaf
        else:
            for child in item:
                n=build(child,node);nodes[node]['children'].append(n);masks[node]|=masks[n]
        tout[node]=len(nodes);return node
    build(shape,-1);pop=np.asarray(populations,np.int64);assert len(pop)==len(leaf_nodes) and (pop>0).all()
    counts=np.asarray([sum(int(p) for j,p in enumerate(pop) if mask>>j&1) for mask in masks],np.int64)
    return dict(nodes=nodes,parent=np.asarray(parent),tin=np.asarray(tin),tout=np.asarray(tout),root=0,
                counts=counts,leaf_nodes=np.asarray(leaf_nodes),populations=pop),masks


def all_covers(tree,node=0):
    children=tree['nodes'][node]['children']
    if not children:return [(),(node,)]
    combinations=[tuple(sorted(sum(parts,()))) for parts in product(*(all_covers(tree,c) for c in children))]
    return [*combinations,(node,)]


def initial_cover(tree,masks,selected,node=0):
    if masks[node]&selected==0:return []
    if masks[node]&selected==masks[node]:return [node]
    return [n for child in tree['nodes'][node]['children'] for n in initial_cover(tree,masks,selected,child)]


def rejects(function):
    try:function()
    except (AssertionError,ValueError,IndexError,TypeError):return
    raise AssertionError('Malformed covering input accepted')


def run():
    from threadpoolctl import threadpool_limits
    threadpool_limits(1);start=time.monotonic();cases_checked=0;budget_checks=0;reverse_checks=0;point_checks=0
    shapes=[((None,None),(None,None)),(None,(None,(None,(None,None)))),
            ((None,None,None),(None,None)),((None,None),(None,None),(None,None)),
            (((None,None),(None,None)),((None,None),(None,None)))]
    for shape in shapes:
        probe,_=fixture(shape,[1]*str(shape).count('None'));nf=len(probe['leaf_nodes'])
        for populations in [np.ones(nf,dtype=int),np.arange(1,nf+1)*2+1]:
            tree,masks=fixture(shape,populations);covers=all_covers(tree)
            literal=[(len(c),int(tree['counts'][list(c)].sum()),tuple(c),sum(masks[n] for n in c)) for c in covers]
            for selected in range(1,1<<nf):
                original=np.asarray(initial_cover(tree,masks,selected),np.int32);payload=int(tree['counts'][original].sum())
                points,work=core.frontier(tree,original);rev,wrev=core.frontier(tree,original[::-1]);assert points==rev and work==wrev
                reverse_checks+=1;cases_checked+=1
                # Oracle enumerates every antichain, including redundant empty-only subtrees.
                candidates=[r for r in literal if r[3]&selected==selected]
                for k,(p,c) in points.items():
                    assert len(c)==k and sum(masks[n] for n in c)&selected==selected
                    assert p==int(tree['counts'][list(c)].sum());point_checks+=1
                for bulk in range(payload,int(tree['counts'][0])+1):
                    for fraction in [.25,.5,1.]:
                        cover,d=core.select(points,payload,bulk,fraction)
                        expected=min(r[:3] for r in candidates if r[1]<=d['payload_ceiling'])
                        assert (d['request_count'],d['loaded_references'],tuple(cover))==expected
                        budget_checks+=1
    tree,masks=fixture(((None,None),(None,None)),[2,3,5,7]);valid=np.asarray([2,5],np.int32)
    for bad in [np.array([],int),np.array([2,2]),np.array([-1]),np.array([99]),np.array([0,2]),np.array([2.]),np.array([[2]])]:
        rejects(lambda bad=bad:core.frontier(tree,bad))
    points,_=core.frontier(tree,valid)
    rejects(lambda:core.select(points,7,6,1.));rejects(lambda:core.select(points,7,17,.3))
    intent=read(experiment.INTENT);assert intent['policies']==core.POLICIES
    experiment.parent.validate();cases=[]
    for support,count in experiment.parent.CASES:
        c,r=experiment.parent.validated_case(support,count);route=read(c['routes'])
        assert route['registration']==bind(c['registration']) and route['source_index']==bind(c['source_index'])
        assert route['evaluation_truth_opened'] is False and 'distance_kernel' in route['arms']
        cases.append(dict(support=support,count=count,key=c['key'],parent_routes=bind(c['routes']),source_index=bind(c['source_index'])))
    captured=[];published={};fakeq=dict(cases=cases)
    def fakebind(path):
        if Path(path).exists():return bind(path)
        return dict(path=str(path),sha256='fixture-'+hashlib.sha256(str(path).encode()).hexdigest())
    def capture(identifier,argv,**kw):
        spec=dict(id=identifier,argv=list(map(str,argv)),gpu=False,is_fit=False,seconds=kw['seconds'],threads=kw['threads'],memory_gib=kw['memory'],disk_gib=kw['disk'],expected_outputs=list(map(str,kw['outputs'])),env={})
        validate_job(spec,read(ROOT/'campaign.json'));captured.append((spec,kw))
    with patch.multiple(experiment,validate=lambda:None,read=lambda p:fakeq,bind=fakebind,job=capture,immutable=lambda p,v:published.update({str(p):v})):
        experiment.admit()
    assert len(captured)==1 and len(published)==1
    spec,kw=captured[0];assert spec['gpu'] is False and spec['is_fit'] is False
    assert not any('scores' in str(p) or 'truth' in str(p) for p in kw['dependencies'])
    immutable(experiment.QUAL,dict(status='passed',source=bind(__file__),producer=bind(experiment.__file__),core=bind(core.__file__),intent=bind(experiment.INTENT),
        bound_sources=[bind(p) for p in [experiment.parent.__file__,*experiment.parent.numerical_sources()]],cases=cases,
        independent_exhaustive_selected_sets=cases_checked,integer_budget_and_slack_checks=budget_checks,frontier_feasibility_checks=point_checks,
        reversed_cover_identity_checks=reverse_checks,malformed_input_rejections=9,binary_and_multiway_shapes=len(shapes),
        original_four_source_route_provenances_verified=True,virtual_bounded_source_only_jobs=1,
        no_new_actual_candidate_outcomes_opened=True,no_actual_jobs_written=True,
        scope='Core and source-feasibility qualification only. A separate complete scoring/gating pipeline qualification is required before retrieval admission.',
        elapsed_seconds=time.monotonic()-start,completed_utc=now()))
    print('R54 core qualified',cases_checked,budget_checks,flush=True)


if __name__=='__main__':run()
