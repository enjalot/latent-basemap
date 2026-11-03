"""Training-only source-graph atlas with independently voted unseen owners."""
from .common import *
from .atlas_partition import graph,metis,floorplan
from .scale_geometry import Rectangles
import numpy as np
import sys
import time


def vote_owner(anchor_owners):
    # Majority of exact training anchors; ties choose the nearest anchor's group.
    matches=(anchor_owners[:,:,None]==anchor_owners[:,None,:]).sum(axis=2)
    return anchor_owners[np.arange(len(anchor_owners)),np.argmax(matches,axis=1)]


def run(parts='256'):
    start=time.monotonic();parts=int(parts);regp=ROOT/'registrations/round4-actual2m-atlas-v1.json';reg=read(regp)
    assert parts==reg['parts'];manifest=read(ROOT/'data/scale2m/manifest.json');parent=manifest['parents']['2']
    y=np.asarray(np.load(parent['roles']['train_2m']['path']),np.float64)
    knn=np.asarray(np.load(manifest['source_graph']['indices']['path'],mmap_mode='r'))
    a=graph(knn);owner,cut=metis(a,parts);del a
    lo,hi,geometry=floorplan(y,owner);counts=np.bincount(owner)
    name=f'scale2m-N2-metis{parts}-s42';out=ROOT/'partitions'/name;out.mkdir()
    for fn,arr in [('owner.i32.npy',owner),('lower.f64.npy',lo),('upper.f64.npy',hi)]:np.save(out/fn,arr)
    p=dict(status='complete',name=name,dataset='openalex-denseon',training_rows=2000000,dimension=2,method='metis',
        requested_leaves=parts,realized_leaves=parts,parent=parent['receipt'],owner=bind(out/'owner.i32.npy'),
        lower=bind(out/'lower.f64.npy'),upper=bind(out/'upper.f64.npy'),geometry=geometry,cut_weight=cut,
        training_source_graph=manifest['source_graph'],training_graph_coverage=float((owner[knn]==owner[:,None]).mean()),
        occupancy_quantiles=np.quantile(counts,[0,.05,.5,.95,1]).tolist(),selection_roles=['train_2m'],
        routing='majority of exact source15 training-anchor owners; ties resolved by nearest anchor group; owner frozen before local layout',
        new_coarse_atlas=True,registration=bind(regp),source=bind(Path(__file__)),completed_utc=now())
    write(out/'partition.json',p)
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
    print('SCALE ATLAS READY',name,p['training_graph_coverage'],audits['dev_queries'],time.monotonic()-start,flush=True)


if __name__=='__main__':run(*sys.argv[1:])
