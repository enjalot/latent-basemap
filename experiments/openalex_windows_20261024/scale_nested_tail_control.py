"""Training-only coarse controls, exposed through the same insertion and scoring paths."""
from .common import *
from .scale_geometry import Rectangles
import numpy as np
import sys


def run(partition):
    regp=ROOT/'registrations/round31-v1.json';reg=read(regp);assert partition == read(ROOT/'registrations/round31-geometry-selection-v1.json')['chosen']['name']
    pf=ROOT/'partitions'/partition/'partition.json';p=read(pf);assert p['training_rows']==2000000
    manifest=read(ROOT/'data/scale2m/manifest.json');raw=manifest['parents'][str(p['dimension'])]
    cp=pf.parent/'coarse-parent.json';coarse=read(cp) if cp.exists() else None
    roles={role:r['coordinates'] for role,r in coarse['roles'].items()} if coarse else raw['roles']
    name=partition+'-coarse-control';out=ROOT/'fits'/name;out.mkdir()
    record=dict(status='complete',name=name,partition=bind(pf),coordinates=roles['train_2m'],local=roles['train_2m'],local_coordinates_are_world=True,
        engine='coarse_control',training_rows=2000000,dimension=p['dimension'],optimization_steps=0,parameters=0,
        selection_roles=['train_2m'],source=bind(Path(__file__)),registration=bind(regp),completed_utc=now())
    if coarse:record.update(coarse_parent=bind(cp),transforms=coarse['transforms'])
    write(out/'fit.json',record)
    geo=Rectangles(p);folder=ROOT/'placements'/name/'coarse';folder.mkdir(parents=True)
    for role in ['dev_queries','ref_heldout','proj_8m']:
        arr=np.load(roles[role]['path'],mmap_mode='r');count=len(arr);owner,lo,hi=geo.route(arr)
        assert np.isfinite(arr).all() and np.all((arr>=lo)&(arr<=hi))
        witness=np.unique([0,count//2,count-1]);copied=np.array(arr[witness],copy=True)
        np.testing.assert_array_equal(copied[::-1],np.array(arr[witness[::-1]],copy=True))
        for i,row in enumerate(witness):np.testing.assert_array_equal(copied[i],np.array(arr[row:row+1],copy=True)[0])
        jp=folder/f'{role}.00000000-{count}.json'
        write(jp,dict(status='complete',fit=bind(out/'fit.json'),role=role,first=0,rows=count,method='coarse',coordinates=roles[role],
            partition=bind(pf),bitwise_independent_requests=True,independent_request_scope='Identity placement on the already-frozen parent coordinate input; neural forward arithmetic is inherited, not requalified here.',
            independent_request_witnesses=witness.tolist(),training_only_support=True,query_interactions=False,
            source=bind(Path(__file__)),registration=bind(regp),completed_utc=now()))
    print('COARSE SCALE CONTROL READY',name,flush=True)


if __name__=='__main__':run(sys.argv[1])
