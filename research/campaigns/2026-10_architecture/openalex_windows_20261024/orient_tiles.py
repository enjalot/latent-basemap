"""Orthogonal tile-frame alignment with isotropic, owner-contained export."""
from .common import *
import numpy as np
import sys
import time


def procrustes(z,y,weight):
    w=weight/weight.sum();a=z-(z*w[:,None]).sum(axis=0);b=y-(y*w[:,None]).sum(axis=0)
    u,s,vt=np.linalg.svd(a.T@(w[:,None]*b));u[:,-1]*=np.linalg.det(u@vt)
    rotation=u@vt;np.testing.assert_allclose(rotation.T@rotation,np.eye(z.shape[1]),atol=1e-12)
    return rotation


def pack_one(z,lo,hi):
    center=(lo+hi)/2;mid=(z.min(axis=0)+z.max(axis=0))/2
    scale=.98*float(np.min((hi-lo)/np.maximum(np.ptp(z,axis=0),1e-8)))
    return center+(z-mid)*scale,dict(scale=scale,local_center=mid.tolist(),world_center=center.tolist())


def qualify():
    rng=np.random.default_rng(11);z=rng.normal(size=(512,2));theta=.713
    expected=np.array([[np.cos(theta),-np.sin(theta)],[np.sin(theta),np.cos(theta)]])
    y=z@expected+[3.,-7.];rotation=procrustes(z,y,rng.uniform(.1,2,len(z)))
    np.testing.assert_allclose(rotation,expected,atol=1e-12)
    world,t=pack_one(z@rotation,np.array([-2.,-3.]),np.array([4.,2.]))
    before=np.linalg.norm(z[1:]-z[0],axis=1);after=np.linalg.norm(world[1:]-world[0],axis=1)
    np.testing.assert_allclose(after,t['scale']*before,atol=1e-12,rtol=1e-12)
    write(ROOT/'reports/orientation-qualification-v1.json',dict(status='passed',known_rotation_recovered=True,
        within_owner_distances_preserved_up_to_common_scale=True,source=bind(Path(__file__)),completed_utc=now()))
    print('TILE ORIENTATION QUALIFIED',flush=True)


def run(method):
    start=time.monotonic();regp=ROOT/'registrations/round7-v1.json';reg=read(regp);assert method in reg['orientations']
    assert read(ROOT/'reports/orientation-qualification-v1.json')['status']=='passed'
    parent=reg['parent'];fp=ROOT/'fits'/parent/'fit.json';fit=read(fp);p=read(fit['partition']['path'])
    owner=np.load(p['owner']['path']);original=np.asarray(np.load(fit['local']['path']),np.float64)
    local=original.copy();world=np.asarray(np.load(fit['coordinates']['path']),np.float64).copy()
    lo=np.load(p['lower']['path']);hi=np.load(p['upper']['path']);n=len(owner);k=int(owner.max())+1
    knn=np.asarray(np.load(ROOT/'data/legacy255k/knn50.i32.npy',mmap_mode='r')[:,:15]);outside=owner[knn]!=owner[:,None]
    src=np.broadcast_to(np.arange(n)[:,None],knn.shape)[outside];dst=knn[outside]
    def total_energy():return float(np.sum((world[src]-world[dst])**2))
    before=total_energy();trace=[];transforms=[dict(t) for t in fit['transforms']]
    if method in ('neural','boundary'):
        target=np.load(ROOT/'data/legacy255k/oa-2000000-N2-common-v3.npy')
        for cell in range(k):
            rows=np.flatnonzero(owner==cell);weight=np.ones(len(rows))
            if method=='boundary':weight+=9*outside[rows].mean(axis=1)
            rotation=procrustes(original[rows],target[rows],weight);local[rows]=original[rows]@rotation
            world[rows],t=pack_one(local[rows],lo[cell],hi[cell]);transforms[cell]=dict(owner=cell,rotation=rotation.tolist(),**t)
    else:
        assert method=='ghost_sweep';rotations=[]
        for flip in [1.,-1.]:
            for theta in np.arange(32)*2*np.pi/32:
                rotations.append(np.array([[np.cos(theta),-np.sin(theta)],[np.sin(theta),np.cos(theta)]])@np.diag([flip,1.]))
        for sweep in range(2):
            for cell in range(k):
                rows=np.flatnonzero(owner==cell);incident=(owner[src]==cell)|(owner[dst]==cell);ss=src[incident];dd=dst[incident]
                sm=owner[ss]==cell;dm=owner[dd]==cell;sl=np.searchsorted(rows,ss[sm]);dl=np.searchsorted(rows,dd[dm])
                left=world[ss].copy();right=world[dd].copy();best=float(np.sum((left-right)**2));chosen=None
                for index,rotation in enumerate(rotations):
                    value,t=pack_one(original[rows]@rotation,lo[cell],hi[cell])
                    l=left.copy();r=right.copy();l[sm]=value[sl];r[dm]=value[dl];energy=float(np.sum((l-r)**2))
                    if energy<best-1e-10:
                        best=energy;chosen=(value,t,rotation,index)
                if chosen is not None:
                    value,t,rotation,index=chosen;world[rows]=value;local[rows]=original[rows]@rotation
                    transforms[cell]=dict(owner=cell,rotation=rotation.tolist(),candidate=index,**t)
            energy=total_energy();assert energy<=before+1e-8*max(before,1);trace.append(dict(sweep=sweep,global_cross_edge_energy=energy))
    assert np.all((world>=lo[owner])&(world<hi[owner])) and np.isfinite(world).all()
    witnesses=[]
    for cell in range(k):
        rows=np.flatnonzero(owner==cell);take=rows[np.unique([0,len(rows)//2,len(rows)-1])]
        before_distance=np.linalg.norm(original[take[1:]]-original[take[0]],axis=1)
        after_distance=np.linalg.norm(world[take[1:]]-world[take[0]],axis=1)
        np.testing.assert_allclose(after_distance,transforms[cell]['scale']*before_distance,atol=1e-10,rtol=1e-10)
        witnesses.append(int(cell))
    name=parent+'-orient_'+method;out=ROOT/'fits'/name;out.mkdir()
    np.save(out/'local.f64.npy',local);np.save(out/'coordinates.f64.npy',world)
    write(out/'fit.json',dict(status='complete',name=name,parent=bind(fp),partition=fit['partition'],
        coordinates=bind(out/'coordinates.f64.npy'),local=bind(out/'local.f64.npy'),engine='orientation_'+method,transforms=transforms,
        cross_source_edge_energy_before=before,cross_source_edge_energy_after=total_energy(),trace=trace,
        within_owner_isometry_witnesses=witnesses,owner_bounds_preserved=True,
        interpretation='Orthogonal orientation plus one scalar scale per tile; local point arrangement is unchanged. Cross-edge squared-distance energy is a proxy, not the retrieval metric.',
        source=bind(Path(__file__)),registration=bind(regp),elapsed_seconds=time.monotonic()-start,completed_utc=now()))
    print('ORIENTATION COMPLETE',method,before,total_energy(),flush=True)


if __name__=='__main__':
    if sys.argv[1]=='qualify':qualify()
    else:run(sys.argv[1])
