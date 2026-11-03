"""Restrict a cached joint chart to source-selected children without smoothing."""
from .common import *
import numpy as np
import sys
import time


def run(panel,arm):
    start=time.monotonic();rp=ROOT/'registrations/round51-v1.json';reg=read(rp)
    if panel=='projection-8000000':
        selection=read(ROOT/'registrations/round51-large-selection-v1.json')
        assert selection['launch_large'] and selection['arm']==arm
    fp=ROOT/'fits'/reg['parents'][panel]/'fit.json';parent=read(fp)
    pf=ROOT/'partitions'/reg['partitions'][panel][arm]/'partition.json';part=read(pf)
    assert part['parent_fit']==bind(fp)
    oldp=read(parent['partition']['path']);oldowner=np.load(oldp['owner']['path']);owner=np.load(part['owner']['path'])
    parents=np.load(part['parent_owner']['path']);np.testing.assert_array_equal(parents[owner],oldowner)
    world=np.load(parent['coordinates']['path']);local=np.load(parent['local']['path'])
    selected=np.isin(oldowner,part['selected_parents'])
    from .train import pack
    result,transforms=pack(local,part,owner);result[~selected]=world[~selected]
    np.testing.assert_array_equal(result[~selected],world[~selected])
    from .scale_geometry import Rectangles
    audit=Rectangles(oldp).audit(world,result);route=Rectangles(part).route(result)[0]
    assert audit['ownership_violations']==audit['outside_original_bounds']==0 and audit['finite']
    assert not route[:,0].any() and np.array_equal(route[:,1],owner)
    name=reg['fit_names'][panel][arm];out=ROOT/'fits'/name;out.mkdir()
    np.save(out/'coordinates.f64.npy',result)
    write(out/'fit.json',dict(status='complete',name=name,parent=bind(fp),partition=bind(pf),
        coordinates=bind(out/'coordinates.f64.npy'),local=parent['local'],dimension=2,engine='joint_chart_restriction_without_smoothing',
        inherited_updates=250,additional_optimizer_updates=0,fitted_rows=len(world),reference_count=parent['reference_count'],
        query_count=4096,query_offset=parent['reference_count'],reference_role=parent['reference_role'],panel=panel,arm=arm,
        mode='Joint transductive reference/query relayout; not independent unseen insertion',query_interactions=True,
        all_evaluated_queries_fitted=True,evaluation_truth_used=False,containment=audit,transforms=transforms,
        original_ancestor_owners_preserved=True,unsplit_coordinates_bitwise_unchanged=True,
        source_selection=part['selection'],query_loaded_references=part['query_loaded_references'],
        source=bind(Path(__file__)),registration=bind(rp),elapsed_seconds=time.monotonic()-start,completed_utc=now()))
    print('JOINT ZERO UPDATE',panel,arm,part['query_loaded_references'],flush=True)


if __name__=='__main__':run(*sys.argv[1:])
