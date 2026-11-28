"""Independent per-owner warm/cold refreshes and reproducible batch timings."""
from .common import *
from .reference_core import cold_layout
from experiments.openalex_windows_20261024.joint_bh_core import initial_coordinates,layout
from scipy.spatial import cKDTree
import multiprocessing as mp
import numpy as np
import time
import sys


def episode(path,keys=None):
    p=Path(path);r=read(p);assert r['status']=='complete';a={}
    for k,b in r['arrays'].items():
        if keys is not None and k not in keys:continue
        assert bind(b['path'])==b;a[k]=np.load(b['path'])
    return p,r,a


def pack_one(z,lower,upper):
    z=np.asarray(z,np.float64);mid=(z.min(axis=0)+z.max(axis=0))/2
    scale=float(np.min(.98*(upper-lower)/np.maximum(np.ptp(z,axis=0),1e-8)))
    return (lower+upper)/2+(z-mid)*scale,dict(scale=scale,local_center=mid.tolist(),world_center=((lower+upper)/2).tolist())


def task(args):
    from threadpoolctl import threadpool_limits
    path,arm=args
    with threadpool_limits(limits=1):
        start=time.monotonic();p,r,a=episode(path,{'neighbors','initial','coarse','lower','upper'});seed=20261024+r['cell']
        graph=np.c_[np.arange(r['reference_count']),a['neighbors']]
        t=time.monotonic()
        if arm=='frozen_insert':coords=a['initial'].copy();transform=None;factor=None
        elif arm=='warm250':
            initial,factor=initial_coordinates(a['initial'],r['old_transform'],r['old_count'],'density')
            coords,transform=pack_one(layout(initial,graph,seed),a['lower'],a['upper'])
        else:
            assert arm=='cold1000';factor=None
            coords,transform=pack_one(cold_layout(a['coarse'],graph,seed),a['lower'],a['upper'])
        return r['cell'],coords,dict(optimization_and_packing_seconds=time.monotonic()-t,
            load_and_compute_seconds=time.monotonic()-start,transform=transform,density_initialization_factor=factor)


def save(path,arm,coords,timing,extra=None):
    p,r,a=episode(path,{'initial','lower','upper','rows','old_rows'});assert np.isfinite(coords).all()
    assert np.all((coords>=a['lower'])&(coords<a['upper']))
    old=r['old_count'];np.testing.assert_array_equal(a['rows'][:old],a['old_rows'])
    oldscale=cKDTree(a['initial'][:old]).query(a['initial'][:old],k=16,workers=1)[0][:,15]
    movement=np.linalg.norm(coords[:old]-a['initial'][:old],axis=1)/np.maximum(oldscale,1e-12)
    changed=np.any(coords[:old]!=a['initial'][:old],axis=1)
    if arm=='frozen_insert':assert not changed.any()
    out=ROOT/'tile-updates'/arm/f'cell{r["cell"]:04d}';out.mkdir(parents=True);cp=out/'coordinates.f64.npy';assert not cp.exists();np.save(cp,coords)
    write(out/'fit.json',dict(status='complete',arm=arm,cell=r['cell'],episode=bind(p),coordinates=bind(cp),
        old_count=old,incoming_count=r['incoming_count'],reference_count=len(coords),independent_queries_fitted=0,
        bounds_preserved=True,changed_old_points=int(changed.sum()),old_coordinate_changes_fraction=float(changed.mean()),
        old_movement_over_previous_map15_radius_quantiles=np.quantile(movement,[0,.5,.95,1]).tolist(),
        patch_point_bytes=int((changed.sum()+r['incoming_count'])*24),whole_tile_point_bytes=len(coords)*24,
        write_scope='Only the declared owner row IDs;all other owner payloads are inherited read-only and do not need rewriting.',
        timing=timing,extra=extra or {},source=bind(Path(__file__)),completed_utc=now()))


def run():
    manifest=ROOT/'data/tile-updates/complete.json';m=read(manifest);tasks=[]
    for b in m['episodes']:
        assert bind(b['path'])==b
        tasks.extend((b['path'],arm) for arm in ['frozen_insert','warm250','cold1000'])
    start=time.monotonic();costs=[]
    with mp.get_context('spawn').Pool(4) as pool:
        for args,(cell,coords,timing) in zip(tasks,pool.imap(task,tasks,chunksize=1)):
            save(*args,coords,timing);costs.append(dict(cell=cell,arm=args[1],**timing))
            print('TILE REFRESH COMPLETE',cell,args[1],timing['optimization_and_packing_seconds'],flush=True)
    write(ROOT/'reports/tile-update-cpu-fits-v1.json',dict(status='complete',episodes=bind(manifest),records=costs,
        workers=4,wall_seconds=time.monotonic()-start,summed_cell_worker_seconds=sum(v['load_and_compute_seconds'] for v in costs),
        source=bind(Path(__file__)),completed_utc=now()))


def timings():
    m=read(ROOT/'data/tile-updates/complete.json');paths={read(b['path'])['cell']:b['path'] for b in m['episodes']};records=[]
    for arm in ['warm250','cold1000']:
        single=m['representative_cells']['q50'];start=time.monotonic();cell,coords,t=task((paths[single],arm));wall=time.monotonic()-start
        prior=read(ROOT/'tile-updates'/arm/f'cell{cell:04d}'/'fit.json');np.testing.assert_array_equal(coords,np.load(prior['coordinates']['path']))
        records.append(dict(arm=arm,scope='single_median_tile',cells=[cell],wall_seconds=wall,worker_seconds=t['load_and_compute_seconds'],bitwise_prior_replay=True))
        start=time.monotonic();tasks=[(paths[cell],arm) for cell in m['neighboring_batch']]
        with mp.get_context('spawn').Pool(4) as pool:results=pool.map(task,tasks,chunksize=1)
        wall=time.monotonic()-start
        for cell,coords,t in results:
            prior=read(ROOT/'tile-updates'/arm/f'cell{cell:04d}'/'fit.json');np.testing.assert_array_equal(coords,np.load(prior['coordinates']['path']))
        records.append(dict(arm=arm,scope='four_nearest_spatial_tiles',cells=m['neighboring_batch'],wall_seconds=wall,
            worker_seconds=sum(v[2]['load_and_compute_seconds'] for v in results),bitwise_prior_replay=True))
    write(ROOT/'reports/tile-update-single-batch-timing-v1.json',dict(status='complete',records=records,
        interpretation='Single worker versus4-worker batch;CPU affinity and concurrent jobs recorded by scheduler. Wall comparisons include loading andpool overhead. Not an isolated whole-machine throughput benchmark.',
        source=bind(Path(__file__)),completed_utc=now()))


if __name__=='__main__':{'run':run,'timings':timings}[sys.argv[1]]()
