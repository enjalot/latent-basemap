"""Additional density shape, exact collision and global geometry diagnostics.

These are separate descriptive columns. Neither anisotropy nor differing source
and map radius distributions is by itself proof of a poor semantic map.
"""
from .common import *
from .stage_benchmarks import job
from scipy.stats import rankdata
from scipy.spatial import cKDTree
import numpy as np
import sys
import time


def radius_shape(hd,ld,eps=.001):
    mask=hd>eps;h=np.asarray(hd[mask],np.float64);l=np.asarray(ld[mask],np.float64)
    assert len(h)>2 and np.isfinite(h).all() and np.isfinite(l).all() and (l>=0).all()
    hr=(rankdata(h,method='average')-.5)/len(h);lr=(rankdata(l,method='average')-.5)/len(l)
    bins=np.minimum((hr*10).astype(int),9);deciles=[];median=float(np.median(l))
    for i in range(10):
        take=bins==i
        if not take.any():continue
        q=np.quantile(l[take],[.05,.5,.95])
        deciles.append(dict(source_decile=i,anchors=int(take.sum()),source_radius_range=[float(h[take].min()),float(h[take].max())],
            map_radius_quantiles=q.tolist(),map_radius_over_global_median=(q/median).tolist() if median>0 else None,
            map_rank_quantiles=np.quantile(lr[take],[.05,.5,.95]).tolist(),zero_map_fraction=float((l[take]==0).mean())))
    positive=l>0;logfit=None
    if positive.sum()>2:
        x=np.log(h[positive]);y=np.log(l[positive]);xc=x-x.mean();yc=y-y.mean();variance=float(xc@xc)
        if variance>0:
            slope=float((xc@yc)/variance);residual=yc-slope*xc
            error=np.log(l[positive]/np.median(l[positive]))-np.log(h[positive]/np.median(h[positive]))
            logfit=dict(anchors=int(positive.sum()),source_only_eligible_zero_map_excluded=int((~positive).sum()),
                slope=slope,intercept=float(y.mean()-slope*x.mean()),residual_quantiles=np.quantile(residual,[.01,.05,.5,.95,.99]).tolist(),
                median_normalized_log_radius_difference_quantiles=np.quantile(error,[.01,.05,.5,.95,.99]).tolist(),
                interpretation='Scale-invariant radius-shape diagnostic;source and map dimensions differ,so unit slope or zero log-radius distortion is not an acceptance target.')
    return dict(source_only_eligible_anchors=len(h),eps_hd=eps,deciles=deciles,log_radius_fit_positive_map_only=logfit,
        median_absolute_percentile_displacement=float(np.median(abs(hr-lr))),
        p95_absolute_percentile_displacement=float(np.quantile(abs(hr-lr),.95)),
        zero_map_radius_count=int((l==0).sum()))


def geometry(xy,ids,hd,ld,threads=4):
    xy=np.asarray(xy,np.float64);center=xy.mean(axis=0);dx=xy-center
    cov=dx.T@dx/len(xy);eigen=np.linalg.eigvalsh(cov).clip(0);total=float(eigen.sum())
    fractions=eigen/total if total>0 else np.zeros_like(eigen)
    lo=xy.min(axis=0);hi=xy.max(axis=0);span=hi-lo;scale=np.where(span>0,span,1.)
    bins=np.minimum(63,np.floor((xy-lo)/scale*64).astype(np.int64));flat=bins[:,0].copy()
    for axis in range(1,xy.shape[1]):flat=flat*64+bins[:,axis]
    count=np.bincount(flat,minlength=64**xy.shape[1]);mass=count[count>0]/len(xy)
    _,dups=np.unique(xy,axis=0,return_counts=True)
    tree=cKDTree(xy);distance,index=tree.query(xy[ids],k=16,workers=threads)
    neighbor=np.empty((len(ids),15),np.float64)
    for i in range(len(ids)):
        take=distance[i][index[i]!=ids[i]];neighbor[i]=take[:15]
    np.testing.assert_allclose(neighbor.mean(axis=1),ld,rtol=1e-12,atol=1e-14)
    witness=[]
    for row in [0,len(ids)//2,len(ids)-1]:
        d=np.sqrt(np.sum((xy-xy[ids[row]])**2,axis=1));d[ids[row]]=np.inf
        expected=np.sort(np.partition(d,14)[:15]);np.testing.assert_allclose(neighbor[row],expected,rtol=1e-12,atol=1e-14)
        witness.append(int(ids[row]))
    eligible=hd>.001
    return dict(reference_rows=len(xy),dimension=xy.shape[1],coordinate_bounds=[lo.tolist(),hi.tolist()],
        covariance_eigenvalues=eigen.tolist(),covariance_variance_fractions=fractions.tolist(),
        smallest_to_largest_variance_ratio=float(eigen[0]/eigen[-1]) if eigen[-1]>0 else None,
        participation_ratio=float(total**2/(eigen@eigen)) if total>0 else 0.,
        exact_coordinate_duplicates=dict(unique_positions=len(dups),rows_in_duplicate_groups=int(dups[dups>1].sum()),
            excess_rows=int((dups-1).sum()),largest_group=int(dups.max())),
        bounding_box_grid64=dict(occupied_cells=int((count>0).sum()),cell_count=len(count),
            entropy_bits=float(-(mass*np.log2(mass)).sum()),effective_occupied_cells=float(np.exp(-(mass*np.log(mass)).sum())),
            maximum_point_fraction=float(mass.max()),normalization='Each coordinate axis uses full observed bounds;interpret alongside covariance anisotropy.'),
        source_eligible_anchor_nearest_map_neighbor=dict(anchors=int(eligible.sum()),exact_zero_count=int((neighbor[eligible,0]==0).sum()),
            nearest_quantiles=np.quantile(neighbor[eligible,0],[0,.01,.05,.5,.95,.99,1]).tolist(),
            fifteenth_quantiles=np.quantile(neighbor[eligible,-1],[0,.01,.05,.5,.95,.99,1]).tolist()),
        self_excluded_mean15_radius_replay=True,dense_neighbor_witnesses=witness)


def qualify():
    h=np.geomspace(.01,2,100);l=7*h**2;s=radius_shape(h,l)
    np.testing.assert_allclose(s['log_radius_fit_positive_map_only']['slope'],2.,atol=1e-14)
    assert s['median_absolute_percentile_displacement']==0
    t=radius_shape(h,13*l);np.testing.assert_allclose(s['log_radius_fit_positive_map_only']['median_normalized_log_radius_difference_quantiles'],t['log_radius_fit_positive_map_only']['median_normalized_log_radius_difference_quantiles'],atol=1e-14)
    rng=np.random.default_rng(700);xy=rng.normal(size=(80,3));xy[:17]=xy[17];ids=np.arange(20)
    from experiments.metrics.density_v3 import low_d_radii
    ld=low_d_radii(xy,ids,threads=1);g=geometry(xy,ids,np.ones(20),ld,threads=1)
    assert g['exact_coordinate_duplicates']['largest_group']==18 and g['exact_coordinate_duplicates']['excess_rows']==17
    assert g['source_eligible_anchor_nearest_map_neighbor']['exact_zero_count']==18
    xy[:,1:]=0;g=geometry(xy,ids,np.ones(20),low_d_radii(xy,ids,threads=1),threads=1)
    assert g['smallest_to_largest_variance_ratio']==0 and g['participation_ratio']==1
    write(ROOT/'reports/density-shape-qualification-v1.json',dict(status='passed',known_power_slope=True,
        radius_rescaling_invariant=True,exact_duplicate_counts=True,collapsed_dimensions_detected=True,
        dense_self_excluded_neighbor_oracle=True,source=bind(Path(__file__)),completed_utc=now()))


def output(path):return ROOT/'reports/density-shape'/Path(path).relative_to(ROOT/'reports')


def run(path):
    start=time.monotonic();p=Path(path);d=read(p);assert d['status']=='complete'
    qualification=ROOT/'reports/density-shape-qualification-v1.json';q=read(qualification)
    assert q['status']=='passed' and q['source']==bind(Path(__file__))
    assert bind(d['source_radii']['path'])==d['source_radii'];s=read(d['source_radii']['path'])
    for b in [s['ids'],s['radii'],d['map_radii'],d['coordinates']]:assert bind(b['path'])==b
    ids=np.load(s['ids']['path']);hd=np.load(s['radii']['path']);ld=np.load(d['map_radii']['path'])
    xy=np.load(d['coordinates']['path'],mmap_mode='r')[:s['reference_count']]
    result=dict(status='complete',density=bind(p),source_radii=d['source_radii'],coordinates=d['coordinates'],
        radius_shape=radius_shape(hd,ld),geometry=geometry(xy,ids,hd,ld),
        anchor_policy='All10000 measured source-only pool rows withsource radius>.001 for shape statistics;full map for duplicates and covariance.',
        interpretation='Exploratory diagnostics,not selection gates. Radius correlation can coexist with collision or compression;global anisotropy and source/map shape mismatch can also reflect meaningful structure. Inspect alongside exact retrieval,tile loading and examples.',
        qualification=bind(qualification),source=bind(Path(__file__)),elapsed_seconds=time.monotonic()-start,completed_utc=now())
    write(output(p),result)


def stage():
    q=ROOT/'reports/density-shape-qualification-v1.json';assert read(q)['status']=='passed'
    paths=set()
    for qp in (ROOT/'queue').glob('*.json'):
        item=read(qp)
        if (ROOT/'queue-cancelled'/(item['id']+'.json')).exists():continue
        sp=read(item['job']['path'])
        if MODULE+'.density_map' in sp['argv']:paths.update(sp['expected_outputs'])
    for p in sorted(paths):
        digest=hashlib.sha256(p.encode()).hexdigest()[:20]
        job('density-shape-'+digest,[PYTHON,'-m',MODULE+'.density_shape','run',p],seconds=600,threads=4,memory=8,disk=.01,
            outputs=[output(p)],dependencies=[p,q],priority=96)
    immutable(ROOT/'registrations/density-shape-v1.json',dict(status='registered',density_reports=sorted(paths),qualification=bind(q),
        policy='Separate density-shape,exact-map-collision,nearest-radius,global covariance andgrid occupancy columns;no composite or advancement gate.',
        source=bind(Path(__file__)),registered_utc=now()))
    print('DENSITY SHAPE REPORTS QUEUED',len(paths),flush=True)


if __name__=='__main__':{'qualify':qualify,'stage':stage,'run':run}[sys.argv[1]](*sys.argv[2:])
