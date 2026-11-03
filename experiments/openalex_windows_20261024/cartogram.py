"""No-flux density flow inside fixed windows, inspired by diffusion cartograms."""
from .common import *
import numpy as np
import sys
import time


def advect(points,density,targets):
    from scipy.fft import dctn,idctn
    from scipy.ndimage import map_coordinates
    g=density.shape[0];hat=dctn(density,type=2,norm='ortho')
    eigen=4*g*g*np.sin(np.pi*np.arange(g)/(2*g))**2
    lam=eigen[:,None]+eigen[None,:];mass=float(density.sum())
    def field(t):
        rho=idctn(hat*np.exp(-lam*t),type=2,norm='ortho')
        assert rho.min()>0 and abs(float(rho.sum())-mass)<1e-9*mass
        vx=np.zeros((g+1,g));vy=np.zeros((g,g+1))
        vx[1:-1]=-g*(rho[1:]-rho[:-1])/((rho[1:]+rho[:-1])/2)
        vy[:,1:-1]=-g*(rho[:,1:]-rho[:,:-1])/((rho[:,1:]+rho[:,:-1])/2)
        return vx,vy
    def velocity(x,vx,vy):
        a=map_coordinates(vx,[x[:,0]*g,x[:,1]*g-.5],order=1,mode='nearest')
        b=map_coordinates(vy,[x[:,0]*g-.5,x[:,1]*g],order=1,mode='nearest')
        return np.column_stack((a,b))
    x=np.array(points,copy=True,dtype=np.float64);t=0.;steps=0;outputs=[];max_cfl=0.
    for target in targets:
        while t<target-1e-15:
            vx,vy=field(t);vmax=max(float(abs(vx).max()),float(abs(vy).max()),1e-12)
            dt=min(target-t,.35/(g*vmax),.2*(t+1/g**2))
            v=velocity(x,vx,vy);mid=x+.5*dt*v
            assert np.all((mid>=-1e-12)&(mid<=1+1e-12))
            mx,my=field(t+.5*dt);x=x+dt*velocity(mid,mx,my)
            assert np.all((x>=-1e-12)&(x<=1+1e-12))
            x=np.clip(x,np.nextafter(0.,1.),np.nextafter(1.,0.))
            max_cfl=max(max_cfl,dt*g*vmax);t+=dt;steps+=1
            assert steps<20000
        outputs.append(x.copy())
    return outputs,dict(steps=steps,max_cfl=max_cfl,mass=mass,no_flux_faces=True)


def qualify():
    rng=np.random.default_rng(71);x=rng.uniform(.01,.99,(101,2));out,r=advect(x,np.ones((48,48)),[.001,.004])
    assert max(float(abs(v-x).max()) for v in out)<1e-12
    rho=np.ones((48,48));rho[10:18,22:31]+=20
    out,r=advect(x,rho,[.001,.004]);assert np.isfinite(out).all()
    write(ROOT/'reports/cartogram-qualification-v1.json',dict(status='passed',uniform_density_identity=True,
        nonuniform_density_contained=True,finite_volume_neumann_heat_mass_conserved=True,nonuniform=r,
        source=bind(Path(__file__)),completed_utc=now()))


def run(parent_name,weighting):
    assert weighting in ('count','error');start=time.monotonic()
    reg=ROOT/'registrations/round3-v1.json';r=read(reg);assert parent_name==r['parent_name']
    assert read(ROOT/'reports/cartogram-qualification-v1.json')['status']=='passed'
    pf=ROOT/'fits'/parent_name/'fit.json';fit=read(pf);p=read(fit['partition']['path'])
    y=np.load(fit['coordinates']['path']);owner=np.load(p['owner']['path']);lo=np.load(p['lower']['path']);hi=np.load(p['upper']['path'])
    weights=np.ones(len(y))
    if weighting=='error':
        from .refine import rank_residual
        knn=np.load(ROOT/'data/legacy255k/knn50.i32.npy',mmap_mode='r');weights+=3*rank_residual(y,owner,knn)
    from scipy.ndimage import gaussian_filter
    targets=[.001,.004];results=[np.empty_like(y) for _ in targets];cells=[];grid=48
    for cell in range(len(lo)):
        rows=np.flatnonzero(owner==cell);u=(y[rows]-lo[cell])/(hi[cell]-lo[cell]);assert np.all((u>=0)&(u<1))
        ix=np.minimum((u*grid).astype(int),grid-1)
        density=np.bincount(ix[:,0]*grid+ix[:,1],weights=weights[rows],minlength=grid*grid).reshape(grid,grid)
        density=gaussian_filter(density,1,mode='reflect');density+=.1*density.mean()
        outputs,record=advect(u,density,targets)
        for result,moved in zip(results,outputs):result[rows]=lo[cell]+moved*(hi[cell]-lo[cell])
        cells.append(dict(cell=cell,rows=len(rows),**record))
        if cell%8==0:print('density flow',weighting,cell,len(lo),flush=True)
    for target,ynew in zip(targets,results):
        assert np.all((ynew>=lo[owner])&(ynew<hi[owner]))
        name=parent_name+f'-flow-{weighting}-t{target:g}';out=ROOT/'fits'/name;out.mkdir()
        cp=out/'coordinates.f64.npy';np.save(cp,ynew)
        movement=np.linalg.norm((ynew-y)/(hi[owner]-lo[owner]),axis=1)
        write(out/'fit.json',dict(status='complete',name=name,parent=bind(pf),partition=fit['partition'],coordinates=bind(cp),
            engine=f'cartogram_{weighting}_{target:g}',grid=grid,diffusion_time=target,weighting=weighting,
            method='Neumann discrete heat density, velocity=-grad(rho)/rho, RK2 advection withCFL<=.35; per-owner unit rectangle',
            reference='https://arxiv.org/abs/physics/0401102',method_is_adaptation_not_paper_reproduction=True,
            containment='all original half-open owner bounds verified',movement_fraction_quantiles=np.quantile(movement,[0,.5,.95,1]).tolist(),
            cells=cells,elapsed_seconds=time.monotonic()-start,registration=bind(reg),source=bind(Path(__file__)),completed_utc=now()))
    print('density flow complete',parent_name,weighting,time.monotonic()-start,flush=True)


if __name__=='__main__':
    if sys.argv[1]=='qualify':qualify()
    else:run(*sys.argv[1:])
