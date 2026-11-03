"""Density-v3 and collapse diagnostics on a fixed reference universe."""
from .common import *
from experiments.metrics.density_v3 import density_v3,low_d_radii,DensityV3Error
import numpy as np
import sys


def run(registration):
    rp=Path(registration);r=read(rp);sp=Path(r['source_radii']);s=read(sp)
    assert s['status']=='complete'
    for b in [s['ids'],s['radii'],r['coordinates']]:assert bind(b['path'])==b
    ids=np.load(s['ids']['path']);hd=np.load(s['radii']['path']);xy=np.load(r['coordinates']['path'],mmap_mode='r')[:s['reference_count']]
    assert len(xy)==s['reference_count'] and np.isfinite(xy).all()
    results={}
    for eps in [0.,.0001,.001,.01]:
        try:
            results[str(eps)]=density_v3(xy,(ids,hd),anchor_seed=42,n_anchors=8000,eps_hd=eps,threads=4,leave_one_out=eps==.001)
        except DensityV3Error as exc:
            results[str(eps)]=dict(status='undefined',reason=str(exc))
    ld=low_d_radii(xy,ids,k=15,threads=4)
    out=Path(r['output']);out.parent.mkdir(parents=True,exist_ok=True)
    np.save(out.with_suffix('.map_radii.npy'),ld)
    write(out,dict(status='complete',source_radii=bind(sp),coordinates=r['coordinates'],registration=bind(rp),
        reference_count=len(xy),dimension=xy.shape[1],density=results,
        primary_eps=.001,eligibility='Source-only, common across all maps of this exact reference universe; sensitivity masks reported without model-specific tuning.',
        zero_map_radius_count=int((ld==0).sum()),zero_map_radius_with_positive_source_count=int(((ld==0)&(hd>.001)).sum()),
        map_radius_quantiles=np.quantile(ld,[0,.001,.01,.05,.5,.95,.99,1]).tolist(),
        map_radii=bind(out.with_suffix('.map_radii.npy')),source=bind(Path(__file__)),completed_utc=now()))


if __name__=='__main__':run(*sys.argv[1:])
