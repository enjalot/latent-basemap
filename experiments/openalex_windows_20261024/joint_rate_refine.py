"""Allocate child charts under an additive source-recovery loss budget."""
from .common import *
from .adaptive_defect_core import prune_tree
from .scale_geometry import Rectangles
import numpy as np
import time
import sys

def run(panel):
    start=time.monotonic();rp=ROOT/'registrations/round59-v1.json';reg=read(rp)
    if panel=='projection-8000000':
        decision=read(ROOT/'registrations/round59-large-selection-v1.json')
        assert decision['launch_large']
        arms={a:reg['arms'][a] for a in decision['eligible_arms']}
    else: arms=reg['arms']
    statistics=ROOT/'data/joint-defect'/panel/'complete.json';stats=read(statistics)
    assert stats['status']=='complete'
    fp=ROOT/'fits'/reg['parents'][panel]/'fit.json';fit=read(fp)
    assert bind(fp)==stats['parent_fit']
    assert fit['all_evaluated_queries_fitted'] and fit['query_interactions']
    pp=read(fit['partition']['path']);assert bind(fit['partition']['path'])==fit['partition']
    cp_path=Path(stats['proposal']['path']);assert bind(cp_path)==stats['proposal'];cp=read(cp_path)
    assert read(cp['parent_fit']['path'])['partition']==fit['partition']
    for b in [fit['coordinates'],stats['preview'],stats['qualification']]:assert bind(b['path'])==b
    qualification_path=Path(stats['qualification']['path'])
    assert read(qualification_path)['core']==bind(Path(__file__).with_name('adaptive_defect_core.py'))
    world=np.load(fit['coordinates']['path'],mmap_mode='r');refined=np.load(stats['preview']['path'],mmap_mode='r')
    oldowner=np.load(pp['owner']['path']);fine=np.load(cp['owner']['path']);ancestor=np.load(cp['parent_owner']['path'])
    np.testing.assert_array_equal(ancestor[fine],oldowner)
    records=stats['records'];n=fit['reference_count'];N=len(world)
    oldcounts=np.bincount(oldowner[:n],minlength=pp['realized_leaves'])
    finecounts=np.bincount(fine[:n],minlength=cp['realized_leaves'])
    choices=[]
    for record in records:
        parent=record['parent'];cost=max(0.,-record['difference'])*record['points']/N
        benefit=(int(oldcounts[parent])**2-sum(int(v)**2 for v in finecounts[ancestor==parent]))/n
        assert cost>=0 and benefit>=0
        choices.append(dict(parent=parent,cost=cost,benefit=benefit))
    choices.sort(key=lambda v:(0 if v['cost']==0 else 1,-v['benefit']/max(v['cost'],1e-300),v['parent']))
    assert len({v['parent'] for v in choices})==len(records)
    work=ROOT/'data/joint-rate-distortion'/panel;work.mkdir(parents=True)
    for arm,budget in arms.items():
        keep=np.zeros(pp['realized_leaves'],bool);spent=0.
        for choice in choices:
            if choice['benefit']>0 and spent+choice['cost']<=budget+1e-15:
                keep[choice['parent']]=True;spent+=choice['cost']
        actual=sum(v['points']*v['difference'] for v in records if keep[v['parent']])/N
        assert spent<=budget+1e-14 and actual>=-spent-1e-14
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
        part=dict(pp,name=name,method='joint_global_source_budget',realized_leaves=len(lower),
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
            dimension=2,engine='greedy_loading_per_source_loss_budget',additional_optimizer_updates=0,
            fitted_rows=len(world),reference_count=n,query_count=4096,query_offset=n,reference_role=fit['reference_role'],panel=panel,arm=arm,
            mode='Joint transductive reference/query relayout; not independent unseen insertion',query_interactions=True,
            all_evaluated_queries_fitted=True,evaluation_truth_used=False,containment=audit,
            original_512_owners_preserved=True,original_256_ancestors_preserved=True,unsplit_coordinates_bitwise_unchanged=True,
            query_loaded_references=loading,source_statistics=bind(statistics),selected_parents=int(keep.sum()),
            global_source_loss_budget=budget,positive_source_loss_spent=spent,actual_mean_source_recall_change=actual,selection_records=choices,source=bind(Path(__file__)),registration=bind(rp),
            qualification=bind(qualification_path),elapsed_seconds=time.monotonic()-start,completed_utc=now()))
        print('JOINT GLOBAL BUDGET',panel,arm,int(keep.sum()),len(lower),loading,flush=True)
    write(work/'policies-complete.json',dict(status='complete',statistics=bind(statistics),
        fits={arm:bind(ROOT/'fits'/name/'fit.json') for arm,name in [(arm,reg['fit_names'][panel][arm]) for arm in arms]},
        source=bind(Path(__file__)),registration=bind(rp),completed_utc=now()))


if __name__=='__main__':run(sys.argv[1])
