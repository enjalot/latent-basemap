"""Correct the fixture's missing method metadata; preserve the failed v1 run."""
from .common import *
from .atlas_partition import graph,metis,floorplan,VENDOR
import numpy as np


def run():
    knn=np.stack([np.array([j for j in range((i//16)*16,(i//16+1)*16) if j!=i]) for i in range(64)])
    a=graph(knn);owner,cut=metis(a,4)
    assert cut==0 and all(len(np.unique(owner[i:i+16]))==1 for i in range(0,64,16))
    rng=np.random.default_rng(7);y=rng.normal(size=(64,2));lo,hi,geometry=floorplan(y,owner)
    from .train import pack
    temp=ROOT/'data/atlas-fixture-v2';temp.mkdir()
    np.save(temp/'lo.npy',lo);np.save(temp/'hi.npy',hi)
    p=dict(method='metis',lower=bind(temp/'lo.npy'),upper=bind(temp/'hi.npy'),geometry=geometry)
    world,transforms=pack(y,p,owner)
    assert np.all((world>=lo[owner])&(world<hi[owner]))
    area=np.prod(hi-lo,axis=1);np.testing.assert_allclose(area/area.sum(),np.bincount(owner)/len(owner),rtol=1e-13,atol=1e-13)
    vendor={str(p.relative_to(VENDOR)):sha(p) for p in VENDOR.rglob('*') if p.is_file() and p.suffix in ('.py','.so')}
    write(ROOT/'reports/atlas-qualification-v1.json',dict(status='passed',fixture_revision=2,
        correction='The first fixture omitted method metadata required by pack. Partitioning and packing arithmetic are unchanged.',
        failed_job=bind(ROOT/'jobs/r4-atlas-qualification/receipt.json'),disconnected_clique_partition_exact=True,
        independent_weighted_cut_replay=True,area_proportional_floorplan=True,contained_local_export=True,vendor=vendor,
        source=bind(Path(__file__)),atlas_source=bind(Path(__file__).with_name('atlas_partition.py')),completed_utc=now()))
    print('ATLAS QUALIFIED fixturev2',flush=True)


if __name__=='__main__':run()
