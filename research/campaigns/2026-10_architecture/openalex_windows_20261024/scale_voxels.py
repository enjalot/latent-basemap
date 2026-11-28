"""Matched actual2M graph owners embedded in separate three-dimensional voxels."""
from .common import *
from .scale_atlas import vote_owner
from .scale_geometry import Rectangles
import numpy as np
import copy
import sys
import time


def run():
    start=time.monotonic();regp=ROOT/'registrations/round25-v1.json';reg=read(regp)
    manifest=read(ROOT/'data/scale2m/manifest.json');parent=manifest['parents']['3']
    fp=ROOT/'fits'/reg['parent2d']/'fit.json';fit=read(fp);original=read(fit['partition']['path'])
    p=copy.deepcopy(original);p['dimension']=3;p['name']='scale2m-N3-metis256extruded-s42';p['parent']=parent['receipt']
    lo2=np.load(original['lower']['path']);hi2=np.load(original['upper']['path']);height=float(np.median(np.sqrt(np.prod(hi2-lo2,axis=1))))
    lo=np.column_stack((lo2,np.full(len(lo2),-height/2)));hi=np.column_stack((hi2,np.full(len(lo2),height/2)))
    name=p['name'];out=ROOT/'partitions'/name;out.mkdir();np.save(out/'lower.f64.npy',lo);np.save(out/'upper.f64.npy',hi)
    p['lower']=bind(out/'lower.f64.npy');p['upper']=bind(out/'upper.f64.npy')
    for node in p['geometry']['nodes']:node['lo'].append(-height/2);node['hi'].append(height/2)
    p['geometry']['cell_type']='Extruded rectangularvoxels withsameXYownersandsharedZextent; no crossownerrelayout'
    p['geometry']['extrusion_height']=height;p['same_source_owners_as']=fit['partition']
    p.update(source=bind(Path(__file__)),registration=bind(regp),completed_utc=now())
    write(out/'partition.json',p);owner=np.load(p['owner']['path']);assert p['owner']==original['owner']
    np.testing.assert_allclose(np.prod(hi-lo,axis=1)/np.prod(hi-lo,axis=1).sum(),np.bincount(owner)/len(owner),atol=1e-13,rtol=1e-13)
    source=read(fit['local_graph']['path']);folder=ROOT/'data/local-graphs'/name;folder.mkdir()
    write(folder/'complete.json',{**source,'partition':bind(out/'partition.json'),'reused_from':fit['local_graph'],
        'owner_identity_equal':True,'source':bind(Path(__file__)),'completed_utc':now()})
    y=np.asarray(np.load(parent['roles']['train_2m']['path']),np.float64);assert y.shape==(2000000,3)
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
        old_coarse=read(fit['coarse_parent']['path'])
        np.testing.assert_array_equal(labels,np.load(old_coarse['roles'][role]['owners']['path']))
        roles[role]=dict(coordinates=bind(path),owners=bind(cp/f'{role}.owners.npy'),rows=len(base),anchors=ar)
        audits[role]=dict(retained_exact_training_anchor_fraction=retained/len(base),route_replay_exact=True,
            note='New coarse ownership; neural coordinates affinely transported and clipped with1%interior margin before local relayout. The margin avoids zero derivative at a bound in the previous bounded optimizer.',
            coordinates_changed_by_float32_or_clipping=touched)
    write(out/'coarse-parent.json',dict(status='complete',name=name+'-coarse-parent',partition=bind(out/'partition.json'),
        corrected_parent=parent['receipt'],roles=roles,transforms=transforms,routing_audits=audits,
        training_only_owner_fit=True,independent_query_owner_votes=True,protected_roles_opened=False,
        source=bind(Path(__file__)),registration=bind(regp),elapsed_seconds=time.monotonic()-start,completed_utc=now()))
    print('SCALE ATLAS READY',name,p['training_graph_coverage'],audits['dev_queries'],time.monotonic()-start,flush=True)



if __name__=='__main__':run()
