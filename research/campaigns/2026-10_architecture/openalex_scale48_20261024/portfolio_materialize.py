"""Assemble a frozen per-owner portfolio without refitting any candidate."""
from .common import *
import copy
import numpy as np
import tempfile
import time
import sys


def assemble(partition, world, records, choices):
    n=len(world);nodes=copy.deepcopy(partition['geometry']['nodes'])
    roots={node['leaf_owner']:i for i,node in enumerate(nodes) if node['leaf_owner'] is not None}
    owner=np.full(n,-1,np.int32);result=np.empty_like(world);lower=[];upper=[];ancestors=[]
    for record,choice in zip(records,choices):
        parent=record['parent'];selected=set(record['options'][choice]['leaves']);local_nodes=record['nodes']
        assert bind(record['arrays']['path'])==record['arrays']
        with np.load(record['arrays']['path']) as arrays:
            rows=arrays['rows']
            np.testing.assert_array_equal(arrays['coordinates_0'],world[rows])
            def append(local,here,parent_index,depth):
                node=local_nodes[local]
                entry=dict(lo=node['lower'],hi=node['upper'],parent=parent_index,depth=depth,
                           population=node['population'],leaf_owner=None)
                nodes[here]=entry
                if local in selected:
                    label=len(lower);lower.append(node['lower']);upper.append(node['upper']);ancestors.append(parent)
                    take=rows[arrays[f'rows_{local}']];assert (owner[take]==-1).all()
                    owner[take]=label;result[take]=arrays[f'coordinates_{local}'];entry['leaf_owner']=label
                else:
                    assert node['children'];children=[]
                    for child in node['children']:
                        target=len(nodes);nodes.append({});children.append(target);append(child,target,here,depth+1)
                    entry.update(axis=node['axis'],threshold=node['threshold'],children=children)
            root=roots[parent];append(0,root,nodes[root]['parent'],nodes[root]['depth'])
    assert (owner>=0).all();counts=np.bincount(owner)
    def population(i):
        node=nodes[i]
        node['population']=int(counts[node['leaf_owner']]) if node['leaf_owner'] is not None else sum(population(j) for j in node['children'])
        return node['population']
    assert population(0)==n
    return dict(coordinates=result,reference_owner=owner,lower=np.asarray(lower),upper=np.asarray(upper),
                ancestor=np.asarray(ancestors,np.int32)),dict(partition['geometry'],nodes=nodes)


def qualify():
    from .adaptive_reference_core import pack_cell
    world=np.array([[.1,.2],[.4,.7],[.6,.3],[.9,.8],[1.1,.2],[1.4,.7],[1.6,.3],[1.9,.8]])
    partition=dict(geometry=dict(nodes=[
        dict(lo=[0,0],hi=[2,1],parent=None,depth=0,population=8,leaf_owner=None,axis=0,threshold=1.,children=[1,2]),
        dict(lo=[0,0],hi=[1,1],parent=0,depth=1,population=4,leaf_owner=0),
        dict(lo=[1,0],hi=[2,1],parent=0,depth=1,population=4,leaf_owner=1)]))
    with tempfile.TemporaryDirectory(dir=ROOT/'data') as directory:
        records=[]
        for parent in [0,1]:
            rows=np.arange(parent*4,parent*4+4);lo=np.array([parent,0.]);hi=np.array([parent+1.,1.])
            axis=parent;threshold=(lo[axis]+hi[axis])/2
            groups=[np.array([0,1]),np.array([2,3])] if parent==0 else [np.array([0,2]),np.array([1,3])]
            nodes=[dict(lower=lo.tolist(),upper=hi.tolist(),population=4,children=[1,2],axis=axis,threshold=threshold)]
            arrays=dict(rows=rows,rows_0=np.arange(4),coordinates_0=world[rows])
            for child,take in enumerate(groups,1):
                cl,ch=lo.copy(),hi.copy()
                if child==1:ch[axis]=threshold
                else:cl[axis]=threshold
                nodes.append(dict(lower=cl.tolist(),upper=ch.tolist(),population=2,children=None))
                arrays[f'rows_{child}']=take
                arrays[f'coordinates_{child}']=pack_cell(world[rows[take]],cl,ch)
            path=Path(directory)/f'parent{parent}.npz';np.savez(path,**arrays)
            records.append(dict(parent=parent,arrays=bind(path),nodes=nodes,options=[dict(leaves=[0]),dict(leaves=[1,2])]))
        root,_=assemble(partition,world,records,[0,0]);np.testing.assert_array_equal(root['coordinates'],world)
        np.testing.assert_array_equal(root['reference_owner'],[0,0,0,0,1,1,1,1])
        split,geometry=assemble(partition,world,records,[1,1])
        np.testing.assert_array_equal(split['reference_owner'],[0,0,1,1,2,3,2,3])
        np.testing.assert_array_equal(split['ancestor'][split['reference_owner']],[0,0,0,0,1,1,1,1])
        assert geometry['nodes'][0]['population']==8
        assert ((split['coordinates']>=split['lower'][split['reference_owner']]) &
                (split['coordinates']<split['upper'][split['reference_owner']])).all()
        for record in records:
            with np.load(record['arrays']['path']) as arrays:
                for child in [1,2]:
                    np.testing.assert_array_equal(split['coordinates'][arrays['rows'][arrays[f'rows_{child}']]],arrays[f'coordinates_{child}'])
    write(ROOT/'reports/portfolio-materialize-qualification-v1.json',dict(status='passed',
        all_root_replay_bitwise=True,noncontiguous_child_membership_exact=True,
        different_parent_split_axes=True,selected_candidate_coordinates_bitwise_unchanged=True,
        original_ownership_and_half_open_bounds_preserved=True,internal_populations_exact=True,
        core=bind(Path(__file__)),completed_utc=now()))


def run(arm):
    start=time.monotonic();rp=ROOT/'registrations/round07-source-portfolio-v1.json';reg=read(rp)
    ep=ROOT/'registrations/round07-portfolio-evaluation-v1.json';evaluation=read(ep)
    assert arm in evaluation['eligible_arms'] and evaluation['parent_registration']==bind(rp)
    qp=ROOT/'reports/portfolio-materialize-qualification-v1.json';q=read(qp)
    assert q['status']=='passed' and q['core']==bind(Path(__file__))
    probe=read(reg['output']);assert bind(reg['output'])==evaluation['probe']
    decision=next(a for a in probe['arms'] if a['arm']==arm);assert decision['proxy_admission_passed']
    families={}
    for name,binding in reg['statistics'].items():
        assert bind(binding['path'])==binding;families[name]=read(binding['path'])['records']
    records=[];choices=[]
    for item in decision['selected']:
        record=families[item['family']][item['parent']];assert record['parent']==item['parent']
        records.append(record);choices.append(item['original_option'])
    fp=Path(reg['parent']['path']);assert bind(fp)==reg['parent'];fit=read(fp)
    assert not fit['query_interactions'] and fit['fitted_rows']==fit['reference_count']==reg['reference_count']
    assert bind(fit['coordinates']['path'])==fit['coordinates'] and bind(fit['partition']['path'])==fit['partition']
    partition=read(fit['partition']['path']);world=np.load(fit['coordinates']['path'],mmap_mode='r')
    arrays,geometry=assemble(partition,world,records,choices);owner=arrays['reference_owner']
    oldowner=np.load(partition['owner']['path'],mmap_mode='r')[:len(world)]
    np.testing.assert_array_equal(arrays['ancestor'][owner],oldowner)
    counts=np.bincount(owner);new_loading=float(np.square(counts.astype(np.float64)).sum()/len(world))
    np.testing.assert_allclose(new_loading,decision['portfolio_reference_weighted_loading'],rtol=0,atol=1e-10)
    from experiments.openalex_windows_20261024.scale_geometry import Rectangles
    audit=Rectangles(partition).audit(world,arrays['coordinates'])
    assert audit['finite'] and audit['ownership_violations']==audit['outside_original_bounds']==0
    name=reg['names'][arm];out=ROOT/'data/adaptive-reference-drafts'/name;out.mkdir(parents=True)
    bindings={}
    for key,value in arrays.items():
        p=out/(key+'.npy');np.save(p,value);bindings[key]=bind(p)
    receipt=dict(decision['portfolio'],original_point_weighted_loading=decision['original_reference_weighted_loading'],
                 new_point_weighted_loading=new_loading,selected_families=decision['selected'])
    write(out/'draft.json',dict(status='complete',name=name,parent_fit=reg['parent'],parent_partition=fit['partition'],
        arrays=bindings,geometry=geometry,reference_count=len(world),realized_leaves=len(counts),decision=receipt,
        containment=audit,source_statistics=bind(reg['output']),registration=bind(rp),evaluation_registration=bind(ep),
        qualification=bind(qp),no_new_candidate_optimization=True,query_coordinates_read=False,
        source=bind(Path(__file__)),elapsed_seconds=time.monotonic()-start,completed_utc=now()))
    print('PORTFOLIO DRAFT',arm,len(counts),new_loading,flush=True)


if __name__=='__main__':
    {'qualify':qualify,'run':run}[sys.argv[1]](*sys.argv[2:])
