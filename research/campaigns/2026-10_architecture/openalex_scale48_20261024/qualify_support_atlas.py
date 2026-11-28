"""Requalify current pure partition/packing functions without touching prior outputs."""
from .common import *
from experiments.openalex_windows_20261024.atlas_partition import graph,metis,floorplan,VENDOR
from experiments.openalex_windows_20261024.train import pack
from experiments.openalex_windows_20261024.scale_geometry import Rectangles
import numpy as np


def run():
    old=read(WINDOW/'reports/atlas-qualification-v1.json')
    for rel,h in old['vendor'].items():assert sha(VENDOR/rel)==h
    knn=np.stack([np.array([j for j in range((i//16)*16,(i//16+1)*16) if j!=i]) for i in range(64)])
    a=graph(knn);owner,cut=metis(a,4)
    assert cut==0 and all(len(np.unique(owner[i:i+16]))==1 for i in range(0,64,16))
    y=np.random.default_rng(7).normal(size=(64,2));lo,hi,geometry=floorplan(y,owner)
    area=np.prod(hi-lo,axis=1);np.testing.assert_allclose(area/area.sum(),np.bincount(owner)/len(owner),rtol=1e-13,atol=1e-13)
    out=ROOT/'data/support-atlas-qualification-v2';out.mkdir();np.save(out/'lo.npy',lo);np.save(out/'hi.npy',hi)
    p=dict(method='metis',lower=bind(out/'lo.npy'),upper=bind(out/'hi.npy'),geometry=geometry)
    world,transforms=pack(y,p,owner);assert np.all((world>=lo[owner])&(world<hi[owner]))
    routed=Rectangles(p).route(world)[0];np.testing.assert_array_equal(routed[:,1],owner);assert not routed[:,0].any()
    write(ROOT/'reports/support-atlas-qualification-v1.json',dict(status='passed',disconnected_clique_zero_cut=True,
        proportional_area=True,contained_export_and_routing=True,vendor=old['vendor'],
        source=bind(REPO/'experiments/openalex_windows_20261024/atlas_partition.py'),
        packing=bind(REPO/'experiments/openalex_windows_20261024/train.py'),
        geometry=bind(REPO/'experiments/openalex_windows_20261024/scale_geometry.py'),
        previous_qualification=bind(WINDOW/'reports/atlas-qualification-v1.json'),
        qualification_source=bind(Path(__file__)),completed_utc=now()))


if __name__=='__main__':run()
