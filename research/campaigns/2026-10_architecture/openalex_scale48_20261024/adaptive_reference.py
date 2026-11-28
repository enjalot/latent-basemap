"""Reference-only multilevel proposals followed by a global source-loss budget."""
from .common import *
from .adaptive_reference_core import reference_prefix,proposals,allocate
import numpy as np
import multiprocessing as mp
import time
import copy
import sys


def task(args):
    graph_binding,coordinate_binding,pf,regp,work,contract=args
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):
        start=time.monotonic();reg=read(regp);p=read(pf);n=p['reference_count']
        assert bind(graph_binding['path'])==graph_binding
        with np.load(graph_binding['path']) as a:rows,indices=reference_prefix(a['rows'],a['indices'],n)
        oldowner=np.load(p['owner']['path'],mmap_mode='r');parent=int(oldowner[rows[0]]);assert (oldowner[rows]==parent).all()
        folder=Path(work)/f'parent{parent:04d}';folder.mkdir(exist_ok=True);receipt=folder/'complete.json'
        if receipt.exists():
            record=read(receipt);assert record['contract']==contract
            assert bind(record['arrays']['path'])==record['arrays'];return record
        world=np.asarray(np.load(coordinate_binding['path'],mmap_mode='r')[rows],np.float64)
        lo=np.load(p['lower']['path'])[parent];hi=np.load(p['upper']['path'])[parent]
        nodes,options=proposals(world,indices,lo,hi,reg['split_rule'],reg['seed']+parent*17)
        arrays={'rows':rows};meta=[]
        for i,node in enumerate(nodes):
            for key in ['rows','coordinates','source_recall']:arrays[f'{key}_{i}']=node[key]
            m={k:v for k,v in node.items() if k not in ['rows','coordinates','source_recall']}
            m['lower']=m['lower'].tolist();m['upper']=m['upper'].tolist();meta.append(m)
        path=folder/'nodes.npz';np.savez(path,**arrays)
        record=dict(status='complete',parent=parent,population=len(rows),nodes=meta,options=options,
            arrays=bind(path),source_graph=graph_binding,contract=contract,reference_only=True,
            worker_seconds=time.monotonic()-start,completed_utc=now())
        write(receipt,record);return record


def run(registration):
    start=time.monotonic();rp=Path(registration);reg=read(rp)
    qp=ROOT/'reports/adaptive-reference-qualification-v1.json';q=read(qp)
    assert q['status']=='passed' and q['core']==bind(Path(__file__).with_name('adaptive_reference_core.py'))
    for b in q['core_dependencies'].values():assert bind(b['path'])==b
    fp=Path(reg['parent']['path']);assert bind(fp)==reg['parent'];fit=read(fp);n=fit['reference_count']
    assert fit['fitted_rows']==n and not fit['query_interactions']
    assert fit['query_rows_in_affinities']==fit['query_rows_in_repulsion']==0
    assert bind(fit['coordinates']['path'])==fit['coordinates'];assert bind(fit['partition']['path'])==fit['partition']
    p=read(fit['partition']['path']);world=np.load(fit['coordinates']['path'],mmap_mode='r')
    gb=reg['graph'];assert bind(gb['path'])==gb;g=read(gb['path']);assert g['partition']==fit['partition']
    work=ROOT/'data/adaptive-reference'/fit['name'];work.mkdir(parents=True,exist_ok=True)
    cp=work/'contract.json';immutable(cp,dict(registration=bind(rp),parent=bind(fp),core=q['core'],qualification=bind(qp),source=bind(Path(__file__))))
    tasks=[(b,fit['coordinates'],fit['partition']['path'],str(rp),str(work),bind(cp)) for b in g['files']]
    records=[]
    with mp.get_context('spawn').Pool(reg['workers']) as pool:
        for rec in pool.imap_unordered(task,tasks,chunksize=1):
            records.append(rec);write(work/'progress.json',dict(completed=len(records),total=len(tasks),elapsed_seconds=time.monotonic()-start,updated_utc=now()))
            if len(records)%32==1:print('REFERENCE BEST BASIS',len(records),len(tasks),time.monotonic()-start,flush=True)
    records.sort(key=lambda x:x['parent']);assert [r['parent'] for r in records]==list(range(p['realized_leaves']))
    assert sum(r['population'] for r in records)==n
    statistics=work/'complete.json';write(statistics,dict(status='complete',parent_fit=bind(fp),records=records,contract=bind(cp),
        reference_only_proposals_and_selection=True,query_coordinates_read_by_proposals=False,query_rows_in_partition_fit=0,
        proxy='Uniform original-parent source15 recall under each candidate leaf-only map15 policy; fractional map cutoff ties. Conditional within-parent source neighbors, not global evaluation truth.',
        qualification=bind(qp),source=bind(Path(__file__)),elapsed_seconds=time.monotonic()-start,completed_utc=now()))
    drafts={}
    for arm,budget in reg['arms'].items():
        decision=allocate(records,n,budget,reg['loss_quantum']);nodes=copy.deepcopy(p['geometry']['nodes'])
        roots={node['leaf_owner']:i for i,node in enumerate(nodes) if node['leaf_owner'] is not None}
        owner=np.full(n,-1,np.int32);result=np.empty_like(world);lower=[];upper=[];ancestors=[]
        for record,choice in zip(records,decision['choices']):
            parent=record['parent'];selected=set(record['options'][choice]['leaves']);local_nodes=record['nodes']
            with np.load(record['arrays']['path']) as a:
                rows=a['rows']
                def append(local,here,parent_index,depth):
                    node=local_nodes[local];entry=dict(lo=node['lower'],hi=node['upper'],parent=parent_index,depth=depth,
                        population=node['population'],leaf_owner=None)
                    nodes[here]=entry
                    if local in selected:
                        label=len(lower);lower.append(node['lower']);upper.append(node['upper']);ancestors.append(parent)
                        take=rows[a[f'rows_{local}']];assert (owner[take]==-1).all()
                        owner[take]=label;result[take]=a[f'coordinates_{local}'];entry['leaf_owner']=label
                    else:
                        assert node['children'];children=[]
                        for c in node['children']:
                            target=len(nodes);nodes.append({});children.append(target);append(c,target,here,depth+1)
                        entry.update(axis=node['axis'],threshold=node['threshold'],children=children)
                root=roots[parent];append(0,root,nodes[root]['parent'],nodes[root]['depth'])
        assert (owner>=0).all();oldowner=np.load(p['owner']['path'])[:n]
        np.testing.assert_array_equal(np.asarray(ancestors)[owner],oldowner)
        counts=np.bincount(owner)
        for node in reversed(nodes):
            # Original coarse nodes precede appended descendants; all leaf
            # populations are already known. Internal totals are set recursively below.
            if node['leaf_owner'] is not None:node['population']=int(counts[node['leaf_owner']])
        def population(i):
            node=nodes[i]
            if node['leaf_owner'] is None:node['population']=sum(population(j) for j in node['children'])
            return node['population']
        assert population(0)==n
        name=reg['names'][arm];out=ROOT/'data/adaptive-reference-drafts'/name;out.mkdir(parents=True)
        arrays={}
        for key,value in [('coordinates',result),('reference_owner',owner),('lower',np.asarray(lower)),('upper',np.asarray(upper)),('ancestor',np.asarray(ancestors,np.int32))]:
            path=out/(key+'.npy');np.save(path,value);arrays[key]=bind(path)
        from experiments.openalex_windows_20261024.scale_geometry import Rectangles
        audit=Rectangles(p).audit(world,result);assert audit['finite'] and audit['ownership_violations']==audit['outside_original_bounds']==0
        decision['original_point_weighted_loading']=sum(r['population']**2 for r in records)/n
        decision['new_point_weighted_loading']=float(np.square(counts.astype(np.float64)).sum()/n)
        np.testing.assert_allclose(decision['original_point_weighted_loading']-decision['new_point_weighted_loading'],decision['loading_reduction'],rtol=1e-12,atol=1e-10)
        draft=out/'draft.json';write(draft,dict(status='complete',name=name,parent_fit=bind(fp),parent_partition=fit['partition'],arrays=arrays,
            geometry=dict(p['geometry'],nodes=nodes),reference_count=n,realized_leaves=len(lower),decision=decision,containment=audit,
            source_statistics=bind(statistics),registration=bind(rp),qualification=bind(qp),source=bind(Path(__file__)),completed_utc=now()))
        drafts[arm]=bind(draft);print('BEST BASIS DRAFT',arm,len(lower),decision['positive_loss_spent'],decision['loading_reduction'],flush=True)
    write(work/'policies-complete.json',dict(status='complete',drafts=drafts,statistics=bind(statistics),registration=bind(rp),completed_utc=now()))


if __name__=='__main__':run(sys.argv[1])
