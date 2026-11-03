"""Independent source/random offsets in full fixed anchor cells within each tile."""
from .common import *
from .scale_place_v2 import context
from .source_micro_core import source_chart
from .microchart import random_disk
from .voronoi_ray import place
import numpy as np
import sys
import time


def run(name,method,role,first='0',count='4096'):
    start=time.monotonic();first=int(first);count=int(count)
    rp=ROOT/'registrations/round30-v1.json';reg=read(rp)
    assert name in reg['teachers']and method in ['voronoi_source10','voronoi_random']
    assert role in ['dev_queries','ref_heldout','proj_8m']
    qp=ROOT/'reports/round30-voronoi-ray-qualification-v1.json';qual=read(qp)
    assert qual['status']=='passed'and qual['core']==bind(Path(__file__).with_name('voronoi_ray.py'))
    manifest,fp,fit,partition,geo,parent,base,teacher,owner=context(name)
    assert partition['dimension']==2 and not owner[:,0].any()
    rb=np.load(parent['roles'][role]['path'],mmap_mode='r')
    ab=manifest['anchors'][role]['neighbors'];assert bind(ab['path'])==ab
    anchors=np.load(ab['path'],mmap_mode='r');assert first+count<=len(rb)
    from experiments.tile_zoom_round2_20261022.score import load_ids
    ids=load_ids('openalex-denseon',role)
    from scipy.spatial import cKDTree
    fields={}
    for cell in np.unique(owner[:,1]):
        points=np.unique(np.asarray(teacher[owner[:,1]==cell],np.float64),axis=0)
        fields[int(cell)]=(cKDTree(points),points)
    feature_path=None;packed=None
    if method=='voronoi_source10':
        feature_path=ROOT/'data/anchor-features'/f'{role}.{first:08d}-{count}.gram120.f32.json'
        feature=read(feature_path)
        assert feature['status']=='complete'and feature['independent_requests_bitwise']and feature['anchors']==ab
        assert bind(feature['gram']['path'])==feature['gram']
        packed=np.load(feature['gram']['path'],mmap_mode='r')
    prep=ROOT/'data/microcharts'/name/'complete.json';pr=read(prep);assert pr['fit']==bind(fp)
    radii=np.load(pr['radii']['path'],mmap_mode='r');assert bind(pr['radii']['path'])==pr['radii']
    def insert(relative):
        rows=first+relative;qo,lo,hi=geo.route(rb[rows]);assert not qo[:,0].any()
        aa=np.asarray(anchors[rows]);mask=np.all(owner[aa]==qo[:,None,:],axis=2);active=mask.any(axis=1)
        assert active.all(),'The selected graph/hierarchy owner must retain an anchor.'
        selected=aa[np.arange(len(rows)),mask.argmax(axis=1)];center=np.asarray(teacher[selected],np.float64)
        direction=source_chart(np.asarray(packed[relative]),np.asarray(teacher[aa],np.float64),mask,.1)if packed is not None else random_disk(ids[rows])
        value=np.asarray(rb[rows],np.float64).copy();extent=np.zeros(len(rows));iterations=np.zeros(len(rows),np.int32);fallback=np.zeros(len(rows),bool)
        for cell in np.unique(qo[:,1]):
            take=np.flatnonzero(active&(qo[:,1]==cell))
            if not len(take):continue
            tree,points=fields[int(cell)]
            v,d=place(tree,points,center[take],direction[take],lo[take],hi[take])
            value[take]=v;extent[take]=d['extent'];iterations[take]=d['iterations'];fallback[take]=d['fallback']
        ratio=np.divide(.9*extent,radii[selected],out=np.zeros(len(rows)),where=radii[selected]>0)
        movement=np.linalg.norm(value-center,axis=1)
        return value,dict(fallback=fallback,empty=~active,iterations=iterations,extent_ratio=ratio,movement=movement)
    out=ROOT/'placements'/name/method;out.mkdir(parents=True,exist_ok=True)
    path=out/f'{role}.{first:08d}-{count}.npy';assert not path.exists()
    values=np.lib.format.open_memmap(path,mode='w+',dtype='<f8',shape=(count,2))
    ratio=np.empty(count);movement=np.empty(count);iterations=np.empty(count,np.int32);fallback=empty=0
    query_owner=geo.route(rb[first:first+count])[0][:,1]
    for cell in np.unique(query_owner):
        rows=np.flatnonzero(query_owner==cell)
        for offset in range(0,len(rows),4096):
            take=rows[offset:offset+4096];v,d=insert(take);values[take]=v
            ratio[take]=d['extent_ratio'];movement[take]=d['movement'];iterations[take]=d['iterations']
            fallback+=int(d['fallback'].sum());empty+=int(d['empty'].sum())
        if cell%64==0:print('VORONOI INSERT',name,method,role,first,int(cell),flush=True)
    values.flush();witness=np.unique([0,count//2,count-1])
    np.testing.assert_array_equal(insert(witness)[0],values[witness])
    np.testing.assert_array_equal(insert(witness[::-1])[0],values[witness[::-1]])
    for row in witness:np.testing.assert_array_equal(insert(np.array([row]))[0][0],values[row])
    audit=geo.audit(rb[first:first+count],values)
    assert audit['finite']and audit['ownership_violations']==audit['outside_original_bounds']==0
    np.testing.assert_array_equal(np.load(path,mmap_mode='r'),values)
    write(path.with_suffix('.json'),dict(status='complete',fit=bind(fp),partition=fit['partition'],role=role,first=first,rows=count,method=method,
        coordinates=bind(path),parent_coordinates=parent['roles'][role],anchors=ab,source_features=bind(feature_path)if feature_path else None,
        microchart_preparation=bind(prep),qualification=bind(qp),containment=audit,bitwise_independent_requests=True,
        independent_request_witnesses=witness.tolist(),identity_fallback_rows=empty,ray_solver_safe_ball_fallback_rows=fallback,
        ray_extent_over_safe_ball_quantiles=np.quantile(ratio,[0,.5,.95,.99,1]).tolist(),
        movement_quantiles=np.quantile(movement,[0,.5,.95,1]).tolist(),ray_iterations_quantiles=np.quantile(iterations,[0,.5,.95,1]).tolist(),
        fixed_owner_and_anchor_voronoi_cells=True,all_new_points_checked_against_exact_nearest_training_generator=True,
        training_only_support=True,query_interactions=False,source=bind(Path(__file__)),core=bind(Path(__file__).with_name('voronoi_ray.py')),
        registration=bind(rp),elapsed_seconds=time.monotonic()-start,completed_utc=now()))
    print('VORONOI INSERT COMPLETE',name,method,role,time.monotonic()-start,flush=True)


if __name__=='__main__':run(*sys.argv[1:])
