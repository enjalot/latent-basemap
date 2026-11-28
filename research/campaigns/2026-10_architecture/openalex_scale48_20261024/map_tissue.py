"""Legacy2D collapse/fog and explicitly descriptive dimensional extensions."""
from .common import *
from experiments.metrics.collapse_fog import map_collapse,map_fog
from scipy.spatial import cKDTree
import numpy as np
import math
import time
import sys


def available_levels(cutoff):
    # Counts are positive integers and the inherited comparison is STRICT <.
    return max(0,int(math.ceil(float(cutoff)))-1)


def collapse3d(xy,workers=4):
    x=np.asarray(xy,np.float32);n,d=x.shape;assert d==3 and n>11
    selected=np.sort(np.random.default_rng(0).choice(n,min(n,20000),replace=False))
    tree=cKDTree(x);dist,_=tree.query(x[selected],k=11,workers=workers)
    r10=float(np.median(dist[:,10]));center=x.mean(axis=0)
    radius=float(np.percentile(np.linalg.norm(x-center,axis=1),90))
    return dict(metric='descriptive_3d_collapse',n_rows=n,n_effective=n,subsampled_for_tree=False,
        dimension=d,sample_size=len(selected),rng_seed=0,k_neighbor=10,radius_pct=90,
        r10_median=r10,map_radius_p90=radius,
        raw_radius_ratio=r10/radius if radius>0 else None,
        dimension_adjusted_ratio=r10/radius*n**(1/d) if radius>0 else None,
        correction='N^(1/3) is the homogeneous3D point-process reference scaling;no legacy2Dcalibration or universal collapse threshold is transferred.')


def fog3d(xy,bins):
    x=xy;n=len(x);sample=x if n<=2000000 else x[np.linspace(0,n-1,2000000).astype(np.int64)]
    lower,upper=np.percentile(np.asarray(sample,np.float32),[.1,99.9],axis=0)
    pad=np.where(upper>lower,.02*(upper-lower),1.);lower-=pad;upper+=pad
    edges=[np.linspace(lower[i],upper[i],bins+1) for i in range(3)]
    counts=np.zeros((bins,bins,bins),np.int64)
    for a in range(0,n,2000000):
        points=np.clip(np.asarray(x[a:a+2000000],np.float32),lower,upper)
        h,_=np.histogramdd(points,bins=edges);counts+=h.astype(np.int64)
    assert counts.sum()==n
    peak=int(counts.max());raw=.01*peak;cutoff=max(raw,1.);occupied=counts>0
    low=occupied&(counts<cutoff)
    return dict(metric='descriptive_3d_fog',n_rows=n,dimension=3,bins=bins,extent_pct=[.1,99.9],
        threshold=.01,lower=lower.tolist(),upper=upper.tolist(),total_points_binned=int(counts.sum()),
        peak_bin_count=peak,low_bin_cutoff=cutoff,low_bin_cutoff_raw=raw,
        resolution_levels=int(math.floor(raw)),degenerate=bool(math.floor(raw)<1),
        occupied_bins=int(occupied.sum()),occupied_bin_fraction=float(occupied.mean()),
        low_density_bins=int(low.sum()),low_density_mass_fraction=float(counts[low].sum()/n),
        fog=float(counts[low].sum()/n),histogram_sha256=hashlib.sha256(counts.tobytes()).hexdigest())


def quality(xy,workers=4):
    n,d=xy.shape;assert d in (2,3) and np.isfinite(xy).all()
    if d==2:
        collapse=map_collapse(xy,workers=workers)
        collapse['raw_radius_ratio']=collapse['r10_over_map_radius_median']
        collapse['dimension_adjusted_ratio']=collapse['r10_over_radius_times_sqrt_n']
        collapse['dimension']=2
        fixed=[256,512,1024];scaled=int(np.ceil(1024*(n/2000000)**.5))
    else:
        collapse=collapse3d(xy,workers)
        fixed=[40,64,100];scaled=int(np.ceil(100*(n/2000000)**(1/3)))
    # Label exact zero extent explicitly rather than serialize NaN as a score.
    for key,value in list(collapse.items()):
        if isinstance(value,float) and not np.isfinite(value):collapse[key]=None
    collapse['undefined_global_extent']=collapse['map_radius_p90']==0
    grids=[]
    for bins in sorted(set(fixed+[max(2,scaled)])):
        result=map_fog(xy,bins=bins) if d==2 else fog3d(xy,bins)
        result['policy']=(['fixed_resolution'] if bins in fixed else [])+(['approximately_fixed_rows_per_bin'] if bins==scaled else [])
        result['positive_integer_count_levels_below_strict_cutoff']=available_levels(result['low_bin_cutoff'])
        result['threshold_cannot_label_any_occupied_bin']=available_levels(result['low_bin_cutoff'])==0
        result['legacy_degenerate_flag_preserved']=result['degenerate']
        result['grid_cells']=bins**d;result['mean_rows_per_grid_cell']=n/bins**d
        grids.append(result)
    return dict(collapse=collapse,fog=grids,
        limitations=['Separate shape diagnostics;no calibrated advancement thresholds.',
            'Dimension adjustment references a homogeneous point process;clusters and anisotropy can change it.',
            'Fog uses a duplicate-sensitive peak count,axis-aligned bins,robust extents andedge clipping. Its number can change with resolution andorientation.',
            'When the strict cutoff permits no positive integer count,the zero fog result is uninformative. The inherited flag misses the exact peak100 boundary.'])


def qualify():
    assert [available_levels(x) for x in [.99,1.,1.01,1.99,2.,2.01]]==[0,0,1,1,1,2]
    rng=np.random.default_rng(82);x=rng.normal(size=(160,3)).astype(np.float32)
    # Distances are dyadic so rotation/reflection and self-exclusion are exact.
    x=np.round(x*8)/8;x[:15]=x[15];c=collapse3d(x,workers=1)
    delta=x[:,None,:].astype(np.float64)-x[None,:,:].astype(np.float64)
    distance=np.linalg.norm(delta,axis=2);np.fill_diagonal(distance,np.inf)
    expected=float(np.median(np.sort(distance,axis=1)[:,9]))
    assert c['r10_median']==expected
    y=x[:,::-1]*8;c2=collapse3d(y,workers=1)
    np.testing.assert_allclose(c['dimension_adjusted_ratio'],c2['dimension_adjusted_ratio'],rtol=2e-7)
    f=fog3d(x,7)
    lo=np.array(f['lower']);hi=np.array(f['upper'])
    dense,_=np.histogramdd(np.clip(x,lo,hi),bins=[np.linspace(lo[i],hi[i],8) for i in range(3)])
    assert f['histogram_sha256']==hashlib.sha256(dense.astype(np.int64).tobytes()).hexdigest()
    two=quality(x[:,:2],workers=1);old_c=map_collapse(x[:,:2],workers=1);old_f=map_fog(x[:,:2])
    for key,value in old_c.items():assert two['collapse'][key]==value
    for key,value in old_f.items():assert next(r for r in two['fog'] if r['bins']==1024)[key]==value
    collapsed=quality(np.zeros((80,3),np.float32),workers=1)
    assert collapsed['collapse']['undefined_global_extent'] and collapsed['collapse']['dimension_adjusted_ratio'] is None
    write(ROOT/'reports/map-tissue-qualification-v1.json',dict(status='passed',
        strict_integer_cutoff_boundaries=True,legacy2d_metrics_unchanged=True,
        dense_self_excluded3d_neighbors=True,three_dimensional_histogram_oracle=True,
        uniform_scale_and_axis_permutation_witness=True,zero_extent_is_undefined=True,
        core=bind(Path(__file__)),legacy_core=bind(REPO/'experiments/metrics/collapse_fog.py'),completed_utc=now()))


def output(path):return ROOT/'reports/map-tissue'/Path(path).relative_to(ROOT/'reports')


def run(path):
    start=time.monotonic();p=Path(path);density=read(p);assert density['status']=='complete'
    qual=ROOT/'reports/map-tissue-qualification-v1.json';q=read(qual)
    assert q['status']=='passed' and q['core']==bind(Path(__file__))
    assert q['legacy_core']==bind(REPO/'experiments/metrics/collapse_fog.py')
    source=read(density['source_radii']['path']);assert bind(density['source_radii']['path'])==density['source_radii']
    assert bind(density['coordinates']['path'])==density['coordinates']
    xy=np.load(density['coordinates']['path'],mmap_mode='r')[:source['reference_count']]
    assert xy.shape==(source['reference_count'],density['dimension'])
    result=quality(xy)
    write(output(p),dict(status='complete',density=bind(p),coordinates=density['coordinates'],source_universe=density['source_radii'],
        reference_count=len(xy),dimension=xy.shape[1],**result,qualification=bind(qual),
        measurement_role='Descriptive metric audit; historical calibration bands andhistorical outcome arrays are not consumed.',
        source=bind(Path(__file__)),elapsed_seconds=time.monotonic()-start,completed_utc=now()))


if __name__=='__main__':{'qualify':qualify,'run':run}[sys.argv[1]](*sys.argv[2:])
