"""Matched source ownership and graphs, with an explicitly separate 3D voxel export."""
from .common import *
import numpy as np
import copy
import time


def run():
    start=time.monotonic();regp=ROOT/'registrations/round7-v1.json';reg=read(regp)
    fit=read(ROOT/'fits'/reg['parent']/'fit.json');original=read(fit['partition']['path'])
    p=copy.deepcopy(original);p['dimension']=3;p['name']='oa-2000000-N3-common-v3-metis32extruded-s42'
    p['parent']=bind(ROOT/'data/legacy255k/oa-2000000-N3-common-v3.json')
    lo=np.load(original['lower']['path']);hi=np.load(original['upper']['path']);height=float(np.median(np.sqrt(np.prod(hi-lo,axis=1))))
    lower=np.column_stack((lo,np.full(len(lo),-height/2)));upper=np.column_stack((hi,np.full(len(lo),height/2)))
    out=ROOT/'partitions'/p['name'];out.mkdir();np.save(out/'lower.f64.npy',lower);np.save(out/'upper.f64.npy',upper)
    p['lower']=bind(out/'lower.f64.npy');p['upper']=bind(out/'upper.f64.npy')
    for node in p['geometry']['nodes']:node['lo'].append(-height/2);node['hi'].append(height/2)
    p['geometry']['cell_type']='disjoint rectangular voxels with the sameXYtiles and a sharedZextent'
    p['geometry']['extrusion_height']=height;p['same_source_owners_as']=fit['partition']
    p['source']=bind(Path(__file__));p['registration']=bind(regp);p['completed_utc']=now()
    write(out/'partition.json',p)
    assert p['owner']==original['owner']
    source=read(fit['local_graph']['path']);folder=ROOT/'data/local-graphs'/p['name'];folder.mkdir()
    write(folder/'complete.json',{**source,'partition':bind(out/'partition.json'),'reused_from':fit['local_graph'],
        'owner_identity_equal':True,'source':bind(Path(__file__)),'completed_utc':now()})
    y=np.load(read(p['parent']['path'])['coordinates']['path']);assert y.shape==(255000,3)
    from .train import pack
    owner=np.load(p['owner']['path']);world,transforms=pack(y,p,owner)
    name=p['name']+'-coarse-control';folder=ROOT/'fits'/name;folder.mkdir();np.save(folder/'coordinates.f64.npy',world)
    write(folder/'fit.json',dict(status='complete',name=name,partition=bind(out/'partition.json'),coordinates=bind(folder/'coordinates.f64.npy'),
        engine='coarse_atlas_control_3d',dimension=3,transforms=transforms,source=bind(Path(__file__)),registration=bind(regp),completed_utc=now()))
    print('EXTRUDED ATLAS READY',p['name'],height,time.monotonic()-start,flush=True)


if __name__=='__main__':run()
