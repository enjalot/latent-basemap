"""Owner-size calibration and finite-volume diffusion inside a unit tile.

These are research kernels, not a reproduction of densMAP or a convergence
guarantee for continuous cartograms. Numerical transport uses a finite grid.
"""
import numpy as np
from scipy.fft import dctn,idctn
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree


def source_edge_radius(source,neighbors):
    source=np.asarray(source,np.float32);neighbors=np.asarray(neighbors)
    assert source.ndim==2 and neighbors.shape==(len(source),15)
    assert neighbors.min()>=0 and neighbors.max()<len(source)
    assert not (neighbors==np.arange(len(source))[:,None]).any()
    result=np.empty(len(source),np.float64)
    for begin in range(0,len(source),128):
        end=min(begin+128,len(source))
        diff=source[neighbors[begin:end]]-source[begin:end,None,:]
        squared=np.sum(diff*diff,axis=2,dtype=np.float32)
        result[begin:end]=np.sqrt(squared.astype(np.float64)).mean(1)
    assert np.isfinite(result).all() and (result>=0).all()
    return result


def map_radius(points):
    points=np.asarray(points,np.float64);assert points.ndim==2 and len(points)>=16
    result=cKDTree(points).query(points,k=16,workers=1)[0][:,1:].mean(1)
    assert np.isfinite(result).all() and (result>=0).all()
    return result


def finite_log_radius(values):
    values=np.asarray(values,np.float64);assert values.ndim==1 and np.isfinite(values).all() and (values>=0).all()
    positive=values[values>0]
    floor=max(float(np.median(positive))*1e-6,1e-12) if len(positive) else 1e-12
    return np.log(np.maximum(values,floor)),dict(floor=floor,values_below_floor=int((values<floor).sum()))


def owner_factors(source_medians,map_medians,populations,strength=.5):
    h,hd=finite_log_radius(source_medians);l,ld=finite_log_radius(map_medians)
    w=np.asarray(populations,np.float64)
    assert h.shape==l.shape==w.shape and (w>0).all() and 0<=strength<=1
    ratio=h-l;normalizer=float(np.quantile(ratio,.9))
    target=np.clip(np.exp(strength*(ratio-normalizer)),.5,1.)
    common=float(np.exp(np.sum(w*np.log(target))/w.sum()))
    return target,np.full_like(target,common),dict(
        log_ratio_q90=normalizer,strength=strength,minimum_factor=.5,
        source_floor=hd,map_floor=ld,matched_weighted_geometric_mean_factor=common)


def homothety(points,lower,upper,factor):
    p=np.asarray(points,np.float64);lower=np.asarray(lower,np.float64);upper=np.asarray(upper,np.float64)
    assert p.shape==(len(p),2) and lower.shape==upper.shape==(2,) and np.all(upper>lower)
    assert 0<factor<=1 and np.all((p>=lower)&(p<upper))
    center=(lower+upper)/2
    result=p.copy() if factor==1 else center+factor*(p-center)
    assert np.all((result>=lower)&(result<upper))
    return result


def deposit(points,values,size):
    """Conservative bilinear deposition on cell centers, with clamped edges."""
    points=np.asarray(points,np.float64);values=np.asarray(values,np.float64)
    assert points.shape==(len(values),2) and size>=4
    assert np.all((points>=0)&(points<=1)) and np.isfinite(values).all()
    pos=np.clip(points*size-.5,0,size-1)
    lo=np.minimum(np.floor(pos).astype(np.int64),size-2);fraction=pos-lo
    grid=np.zeros((size,size),np.float64)
    for i in [0,1]:
        for j in [0,1]:
            weight=(fraction[:,0] if i else 1-fraction[:,0])*(fraction[:,1] if j else 1-fraction[:,1])
            np.add.at(grid,(lo[:,0]+i,lo[:,1]+j),values*weight)
    np.testing.assert_allclose(grid.sum(),values.sum(),rtol=1e-13,atol=1e-12)
    return grid


def density_field(points,source_radius,map_radii,target='source',strength=.25,size=48,sigma=1.5):
    points=np.asarray(points,np.float64)
    assert target in ['source','uniform'] and 0<=strength<=1
    h,hd=finite_log_radius(source_radius);l,ld=finite_log_radius(map_radii)
    assert h.shape==l.shape==(len(points),)
    h=h-np.median(h) if target=='source' else np.zeros_like(h)
    l=l-np.median(l)
    delta=np.clip(h-l,-np.log(4),np.log(4));ratio=np.exp(2*strength*delta)
    if strength==0:field=np.ones((size,size),np.float64)
    else:
        counts=deposit(points,np.ones(len(points)),size)
        mass=deposit(points,ratio,size)
        counts=gaussian_filter(counts,sigma=sigma,mode='reflect')
        mass=gaussian_filter(mass,sigma=sigma,mode='reflect')
        prior=.05*len(points)/(size*size)
        field=(mass+prior)/(counts+prior);field/=field.mean()
    assert np.isfinite(field).all() and field.min()>0
    return field,dict(target=target,strength=strength,size=size,sigma_cells=sigma,
        source_floor=hd,map_floor=ld,log_ratio_clip=float(np.log(4)),background_count_fraction=.05,
        field_min=float(field.min()),field_max=float(field.max()),field_mean=float(field.mean()))


def spectral_state(field):
    field=np.asarray(field,np.float64)
    assert field.ndim==2 and field.shape[0]==field.shape[1] and field.shape[0]>=4
    assert np.isfinite(field).all() and field.min()>0
    n=len(field);modes=4*n*n*np.sin(np.pi*np.arange(n)/(2*n))**2
    return dctn(field,type=2,norm='ortho'),modes[:,None]+modes[None,:]


def heat(coefficient,eigenvalues,time):
    assert time>=0
    return idctn(coefficient*np.exp(-eigenvalues*time),type=2,norm='ortho')


def velocity(density):
    density=np.asarray(density,np.float64);n=len(density)
    assert density.shape==(n,n) and density.min()>0
    vx=np.zeros((n+1,n),np.float64);vy=np.zeros((n,n+1),np.float64)
    vx[1:-1]=-n*(density[1:]-density[:-1])/((density[1:]+density[:-1])*.5)
    vy[:,1:-1]=-n*(density[:,1:]-density[:,:-1])/((density[:,1:]+density[:,:-1])*.5)
    return vx,vy


def interpolate(grid,points,size,offset):
    grid=np.asarray(grid,np.float64);points=np.asarray(points,np.float64)
    coordinates=np.clip(points*size-np.asarray(offset),0,np.array(grid.shape)-1)
    lo=np.minimum(np.floor(coordinates).astype(np.int64),np.array(grid.shape)-2);f=coordinates-lo
    result=np.zeros(len(points),np.float64)
    for i in [0,1]:
        for j in [0,1]:
            result+=(f[:,0] if i else 1-f[:,0])*(f[:,1] if j else 1-f[:,1])*grid[lo[:,0]+i,lo[:,1]+j]
    return result


def speed(fields,points):
    vx,vy=fields;n=vx.shape[1]
    return np.column_stack([interpolate(vx,points,n,(0,.5)),interpolate(vy,points,n,(.5,0))])


def transport(points,field,final_time=2.,maximum_step=.05,cfl=.15,maximum_steps=4096):
    initial=np.asarray(points,np.float64);field=np.asarray(field,np.float64)
    assert initial.shape==(len(initial),2) and np.isfinite(initial).all() and np.all((initial>=0)&(initial<=1))
    assert final_time>0 and maximum_step>0 and 0<cfl<1
    coefficient,eigenvalues=spectral_state(field)
    if np.ptp(field)==0:return initial.copy(),dict(steps=0,constant_field_identity=True,maximum_roundoff_clipping=0.)
    n=len(field);time=0.;steps=0;points=initial.copy();current=velocity(heat(coefficient,eigenvalues,0.));roundoff=0.
    def bounded(value):
        nonlocal roundoff
        error=max(0.,float(-value.min()),float(value.max()-1.))
        assert error<=1e-12,('flow step left its closed computational box',error)
        roundoff=max(roundoff,error)
        return np.clip(value,0,1)
    while time<final_time:
        maximum=max(float(np.abs(current[0]).max()),float(np.abs(current[1]).max()))
        dt=min(maximum_step,final_time-time,cfl/(n*maximum) if maximum else maximum_step)
        middle=velocity(heat(coefficient,eigenvalues,time+dt*.5));last=velocity(heat(coefficient,eigenvalues,time+dt))
        k1=speed(current,points);k2=speed(middle,bounded(points+k1*(dt*.5)))
        k3=speed(middle,bounded(points+k2*(dt*.5)));k4=speed(last,bounded(points+k3*dt))
        points=bounded(points+(k1+2*k2+2*k3+k4)*(dt/6))
        time+=dt;steps+=1;current=last
        assert steps<=maximum_steps,('transport step bound',steps)
    return points,dict(steps=steps,final_time=time,constant_field_identity=False,
        maximum_roundoff_clipping=roundoff,maximum_step=maximum_step,cfl=cfl,
        final_density_max_deviation=float(abs(heat(coefficient,eigenvalues,time)/field.mean()-1).max()))
