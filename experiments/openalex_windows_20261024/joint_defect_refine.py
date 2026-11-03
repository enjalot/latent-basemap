"""Retain previewed child charts only where fitted source recall supports them."""
from .common import *
from .adaptive_defect_core import prune_tree, point_scores
from .slot_swap import topology
from .scale_geometry import Rectangles
import numpy as np
import multiprocessing as mp
import time
import sys


def task(args):
    graph_path, old_path, new_path, parent = args
    start=time.monotonic();graph=np.load(graph_path);rows=graph['rows'];source=graph['indices'][:,1:16]
    scores=[]
    for path in (old_path,new_path):
        world=np.load(path,mmap_mode='r');indptr,indices,weight,*_=topology(np.asarray(world[rows]),source)
        scores.append(point_scores(source,indptr,indices,weight))
    return dict(parent=parent,points=len(rows),before=float(scores[0].mean()),after=float(scores[1].mean()),
        difference=float((scores[1]-scores[0]).mean()),worker_seconds=time.monotonic()-start)


def run(panel):
    start=time.monotonic();rp=ROOT/'registrations/round58-v1.json';reg=read(rp)
    if panel=='projection-8000000':
        assert read(ROOT/'registrations/round58-large-selection-v1.json')['launch_large']
    qualification_path=ROOT/'reports/round38-defect-qualification-v1.json';qualification=read(qualification_path)
    assert qualification['status']=='passed'
    assert qualification['core']==bind(Path(__file__).with_name('adaptive_defect_core.py'))
    assert qualification['topology_core']==bind(Path(__file__).with_name('slot_swap.py'))
    fp=ROOT/'fits'/reg['parents'][panel]/'fit.json';fit=read(fp)
    assert fit['all_evaluated_queries_fitted'] and fit['query_interactions']
    pp=read(fit['partition']['path']);assert bind(fit['partition']['path'])==fit['partition']
    cp_path=ROOT/'partitions'/reg['proposals'][panel]/'partition.json';cp=read(cp_path)
    proposal_parent=read(cp['parent_fit']['path'])
    assert proposal_parent['partition']==fit['partition']
    oldowner=np.load(pp['owner']['path']);fine=np.load(cp['owner']['path']);ancestor=np.load(cp['parent_owner']['path'])
    np.testing.assert_array_equal(ancestor[fine],oldowner)
    assert bind(fit['coordinates']['path'])==fit['coordinates']
    world=np.load(fit['coordinates']['path'],mmap_mode='r')
    selected=np.isin(oldowner,cp['selected_parents'])
    from .train import pack
    refined,transforms=pack(world,cp,fine);refined[~selected]=world[~selected]
    np.testing.assert_array_equal(refined[~selected],world[~selected])
    audit=Rectangles(pp).audit(world,refined)
    assert audit['finite'] and audit['ownership_violations']==audit['outside_original_bounds']==0
    work=ROOT/'data/joint-defect'/panel;work.mkdir(parents=True)
    preview=work/'preview.f64.npy';np.save(preview,refined)
    graph_path=Path(fit['local_graph']['path']);graph=read(graph_path)
    assert bind(graph_path)==fit['local_graph'] and graph['partition']==fit['partition']
    tasks=[]
    for binding in graph['files']:
        assert bind(binding['path'])==binding
        g=np.load(binding['path']);rows=g['rows'];parent=int(oldowner[rows[0]])
        assert (oldowner[rows]==parent).all()
        if parent in cp['selected_parents']:
            tasks.append((binding['path'],fit['coordinates']['path'],str(preview),parent))
    records=[]
    with mp.get_context('spawn').Pool(4) as pool:
        for record in pool.imap_unordered(task,tasks,chunksize=1):
            records.append(record)
            if len(records)%32==0:print('JOINT DEFECT',panel,len(records),len(tasks),time.monotonic()-start,flush=True)
    records.sort(key=lambda value:value['parent'])
    assert [v['parent'] for v in records]==sorted(cp['selected_parents'])
    statistics=work/'complete.json'
    write(statistics,dict(status='complete',parent_fit=bind(fp),proposal=bind(cp_path),preview=bind(preview),
        records=records,worker_seconds=sum(v['worker_seconds'] for v in records),
        source_graph=bind(graph_path),qualification=bind(qualification_path),
        interpretation='All fitted points in each candidate original parent. Exact fractional-cutoff map15 against the same captured within-parent source15; not global evaluation truth.',
        registration=bind(rp),source=bind(Path(__file__)),completed_utc=now()))
    for arm,floor in reg['arms'].items():
        keep=np.zeros(pp['realized_leaves'],bool)
        for record in records:keep[record['parent']]=record['difference']>=floor
        mapping,lower,upper,parents,nodes=prune_tree(pp['geometry']['nodes'],cp['geometry']['nodes'],ancestor,keep)
        owner=mapping[fine];np.testing.assert_array_equal(parents[owner],oldowner)
        result=np.where(keep[oldowner,None],refined,world)
        np.testing.assert_array_equal(result[~keep[oldowner]],world[~keep[oldowner]])
        counts=np.bincount(owner)
        for node in reversed(nodes):
            node['population']=int(counts[node['leaf_owner']]) if node['leaf_owner'] is not None else sum(nodes[i]['population'] for i in node['children'])
        name=reg['fit_names'][panel][arm];out=ROOT/'partitions'/name;out.mkdir()
        for filename,array in [('owner.i32.npy',owner),('lower.f64.npy',lower),('upper.f64.npy',upper),
                ('parent_owner.i32.npy',parents),('keep_fine.bool.npy',keep),('coordinates.f64.npy',result)]:
            np.save(out/filename,array)
        part=dict(pp,name=name,method='joint_post_layout_defect',realized_leaves=len(lower),
            owner=bind(out/'owner.i32.npy'),lower=bind(out/'lower.f64.npy'),upper=bind(out/'upper.f64.npy'),
            parent_owner=bind(out/'parent_owner.i32.npy'),keep_fine=bind(out/'keep_fine.bool.npy'),
            geometry=dict(pp['geometry'],nodes=nodes),geometry_unchanged=False,
            initial=bind(out/'coordinates.f64.npy'),parent_partition=fit['partition'],proposal=bind(cp_path),
            selected_parents=np.flatnonzero(keep).tolist(),source_statistics=bind(statistics),
            source=bind(Path(__file__)),registration=bind(rp),completed_utc=now())
        pf=out/'partition.json';write(pf,part)
        routed=Rectangles(part).route(result)[0]
        assert not routed[:,0].any();np.testing.assert_array_equal(routed[:,1],owner)
        audit=Rectangles(pp).audit(world,result)
        assert audit['finite'] and audit['ownership_violations']==audit['outside_original_bounds']==0
        n=fit['reference_count'];refcounts=np.bincount(owner[:n],minlength=len(lower));oldcounts=np.bincount(oldowner[:n],minlength=pp['realized_leaves'])
        loading=dict(mean=float(refcounts[owner[n:]].mean()),parent_mean=float(oldcounts[oldowner[n:]].mean()))
        loading['ratio']=loading['mean']/loading['parent_mean']
        fitout=ROOT/'fits'/name;fitout.mkdir()
        write(fitout/'fit.json',dict(status='complete',name=name,parent=bind(fp),partition=bind(pf),
            coordinates=bind(out/'coordinates.f64.npy'),local=bind(out/'coordinates.f64.npy'),local_coordinates_are_world=True,
            dimension=2,engine='source_defect_certified_chart_restriction',additional_optimizer_updates=0,
            fitted_rows=len(world),reference_count=n,query_count=4096,query_offset=n,reference_role=fit['reference_role'],panel=panel,arm=arm,
            mode='Joint transductive reference/query relayout; not independent unseen insertion',query_interactions=True,
            all_evaluated_queries_fitted=True,evaluation_truth_used=False,containment=audit,
            original_512_owners_preserved=True,original_256_ancestors_preserved=True,unsplit_coordinates_bitwise_unchanged=True,
            query_loaded_references=loading,source_statistics=bind(statistics),selected_parents=int(keep.sum()),
            mean_parent_source_recall_floor=floor,source=bind(Path(__file__)),registration=bind(rp),
            qualification=bind(qualification_path),elapsed_seconds=time.monotonic()-start,completed_utc=now()))
        print('JOINT DEFECT POLICY',panel,arm,int(keep.sum()),len(lower),loading,flush=True)
    write(work/'policies-complete.json',dict(status='complete',statistics=bind(statistics),
        fits={arm:bind(ROOT/'fits'/name/'fit.json') for arm,name in reg['fit_names'][panel].items()},
        source=bind(Path(__file__)),registration=bind(rp),completed_utc=now()))


if __name__=='__main__':run(sys.argv[1])
