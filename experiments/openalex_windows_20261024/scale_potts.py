"""Actual2M variable-size Potts communities with qualified majority routing."""
from .common import *
from .atlas_partition import graph, floorplan
from .potts_windows import communities, capacity_limits
from .scale_atlas import vote_owner
from .scale_geometry import Rectangles
import numpy as np
import sys
import time


def geometry(resolution):
    start=time.monotonic();resolution=float(resolution)
    rp=ROOT/'registrations/round24-v1.json';reg=read(rp);assert resolution in reg['resolutions']
    qualification=read(ROOT/'reports/round12-potts-qualification-v1.json');assert qualification['status']=='passed'
    for path,digest in qualification['libraries'].items():assert sha(path)==digest
    manifest=read(ROOT/'data/scale2m/manifest.json');parent=manifest['parents']['2']
    y=np.asarray(np.load(parent['roles']['train_2m']['path']),np.float64)
    knn=np.asarray(np.load(manifest['source_graph']['indices']['path'],mmap_mode='r')[:,:15])
    a=graph(knn);raw,quality=communities(a,resolution,42)
    owner,capacity=capacity_limits(a,y,raw,minimum=512,target=32768,maximum=65536)
    lo,hi,extra=floorplan(y,owner);counts=np.bincount(owner)
    coverage=(owner[knn]==owner[:,None]).mean(axis=1)
    name=f'scale2m-N2-potts{resolution:g}-s42';out=ROOT/'partitions'/name;out.mkdir()
    for fn,value in [('owner.i32.npy',owner),('lower.f64.npy',lo),('upper.f64.npy',hi),('raw_owner.i32.npy',raw)]:np.save(out/fn,value)
    write(out/'partition.json',dict(status='complete',name=name,dataset='openalex-denseon',training_rows=2000000,
        dimension=2,method='potts',requested_leaves=None,realized_leaves=len(counts),parent=parent['receipt'],
        owner=bind(out/'owner.i32.npy'),lower=bind(out/'lower.f64.npy'),upper=bind(out/'upper.f64.npy'),raw_owner=bind(out/'raw_owner.i32.npy'),
        geometry=extra,resolution=resolution,seed=42,quality=quality,capacity_postprocessing=capacity,
        training_source_graph=manifest['source_graph'],training_graph_coverage=dict(mean=float(coverage.mean()),quantiles=np.quantile(coverage,[0,.05,.5,.95,1]).tolist()),
        training_point_weighted_owner_population=float(np.sum(counts.astype(np.float64)**2)/len(owner)),
        occupancy_quantiles=np.quantile(counts,[0,.05,.5,.95,1]).tolist(),selection_roles=['train_2m'],
        routing='Majority of exact source15 traininganchor owners; ties choose nearestanchor group. Newcoarseatlas assignedbeforefitting; originalgeometricparent tilemembership changes.',
        new_coarse_atlas=True,qualification=bind(ROOT/'reports/round12-potts-qualification-v1.json'),
        source=bind(Path(__file__)),registration=bind(rp),elapsed_seconds=time.monotonic()-start,completed_utc=now()))
    print('SCALE POTTS GEOMETRY',name,len(counts),coverage.mean(),np.sum(counts.astype(np.float64)**2)/len(owner),flush=True)


def select():
    rp=ROOT/'registrations/round24-v1.json';reg=read(rp);records=[]
    for resolution in reg['resolutions']:
        path=ROOT/'partitions'/f'scale2m-N2-potts{resolution:g}-s42'/'partition.json';p=read(path)
        records.append(dict(name=p['name'],partition=bind(path),coverage=p['training_graph_coverage']['mean'],population=p['training_point_weighted_owner_population'],leaves=p['realized_leaves']))
    eligible=[x for x in records if x['coverage']>=.73 and x['population']<=12000]
    winner=max(eligible,key=lambda x:(x['coverage'],-x['population'],x['name']))if eligible else None
    immutable(ROOT/'registrations/round24-geometry-selection-v1.json',dict(status='selected'if winner else'stopped',chosen=winner,candidates=records,
        rule='Highest trainingcoverage among coverage>=.73 and training-point-weighted population<=12000; no query/referenceoutcomes.',registration=bind(rp),created_utc=now()))
    print('SCALE POTTS SELECTED',winner,flush=True)


def route(partition):
    start=time.monotonic();regp=ROOT/'registrations/round24-v1.json'
    selected=read(ROOT/'registrations/round24-geometry-selection-v1.json');assert selected['status']=='selected'and partition==selected['chosen']['name']
    manifest=read(ROOT/'data/scale2m/manifest.json');parent=manifest['parents']['2']
    pf=ROOT/'partitions'/partition/'partition.json';p=read(pf);out=pf.parent;name=p['name']
    y=np.asarray(np.load(parent['roles']['train_2m']['path']),np.float64)
    owner=np.load(p['owner']['path']);lo=np.load(p['lower']['path']);hi=np.load(p['upper']['path'])
    from .train import pack
    coarse,transforms=pack(y,p,owner);coarse=coarse.astype(np.float32)
    geo=Rectangles(p);actual=geo.route(coarse)[0]
    np.testing.assert_array_equal(actual[:,1],owner);assert not actual[:,0].any()
    roles={};audits={};cp=out/'coarse';cp.mkdir()
    np.save(cp/'train_2m.npy',coarse);roles['train_2m']=dict(coordinates=bind(cp/'train_2m.npy'),rows=2000000)
    scale=np.array([t['scale'] for t in transforms]);local_center=np.array([t['local_center'] for t in transforms]);world_center=np.array([t['world_center'] for t in transforms])
    lf=lo.astype(np.float32);lf=np.where(lf.astype(np.float64)<lo,np.nextafter(lf,np.float32(np.inf)),lf)
    hf=hi.astype(np.float32);hf=np.where(hf.astype(np.float64)<hi,np.nextafter(hf,np.float32(np.inf)),hf);up=np.nextafter(hf,np.float32(-np.inf))
    for role in ['dev_queries','ref_heldout','proj_8m']:
        base=np.load(parent['roles'][role]['path'],mmap_mode='r');ar=manifest['anchors'][role]['neighbors'];assert bind(ar['path'])==ar
        anchors=np.load(ar['path'],mmap_mode='r');path=cp/f'{role}.npy'
        values=np.lib.format.open_memmap(path,mode='w+',dtype='<f4',shape=base.shape)
        labels=np.lib.format.open_memmap(cp/f'{role}.owners.npy',mode='w+',dtype='<i4',shape=(len(base),))
        retained=0.;touched=0
        for first in range(0,len(base),32768):
            sl=slice(first,min(first+32768,len(base)));ao=owner[anchors[sl]];label=vote_owner(ao)
            world=world_center[label]+(np.asarray(base[sl],np.float64)-local_center[label])*scale[label,None]
            innerlo=lo[label]+.01*(hi[label]-lo[label]);innerhi=hi[label]-.01*(hi[label]-lo[label])
            clipped=np.maximum(innerlo,np.minimum(innerhi,world)).astype(np.float32);labels[sl]=label;values[sl]=clipped
            assert np.all((clipped>=lf[label])&(clipped<=up[label]))
            routed=geo.route(clipped)[0];np.testing.assert_array_equal(routed[:,1],label);assert not routed[:,0].any()
            retained+=float((ao==label[:,None]).sum()/15);touched+=int(np.any(world!=clipped,axis=1).sum())
            # Ownership must be independent of processing order.
            np.testing.assert_array_equal(vote_owner(ao[::-1]),label[::-1])
        values.flush();labels.flush()
        roles[role]=dict(coordinates=bind(path),owners=bind(cp/f'{role}.owners.npy'),rows=len(base),anchors=ar)
        audits[role]=dict(retained_exact_training_anchor_fraction=retained/len(base),route_replay_exact=True,
            note='New coarse ownership; neural coordinates affinely transported and clipped with1%interior margin before local relayout. The margin avoids zero derivative at a bound in the previous bounded optimizer.',
            coordinates_changed_by_float32_or_clipping=touched)
    write(out/'coarse-parent.json',dict(status='complete',name=name+'-coarse-parent',partition=bind(out/'partition.json'),
        corrected_parent=parent['receipt'],roles=roles,transforms=transforms,routing_audits=audits,
        training_only_owner_fit=True,independent_query_owner_votes=True,protected_roles_opened=False,
        source=bind(Path(__file__)),registration=bind(regp),elapsed_seconds=time.monotonic()-start,completed_utc=now()))
    print('SCALE ATLAS READY',name,p['training_graph_coverage']['mean'],audits['dev_queries'],time.monotonic()-start,flush=True)



if __name__=='__main__':
    if sys.argv[1]=='select':select()
    elif sys.argv[1]=='route':route(sys.argv[2])
    else:geometry(sys.argv[1])
