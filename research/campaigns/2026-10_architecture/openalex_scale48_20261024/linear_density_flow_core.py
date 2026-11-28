"""Linear density equalization with finite-volume Neumann flux and RK4 points."""
import numpy as np
from scipy.fft import idctn
from .density_transport_core import spectral_state,speed


def state(field):
    field=np.asarray(field,np.float64)
    assert field.ndim==2 and field.shape[0]==field.shape[1] and field.shape[0]>=4
    assert np.isfinite(field).all() and field.min()>0
    coefficient,eigenvalues=spectral_state(field);mean=float(field.mean());n=len(field)
    potential=np.zeros_like(coefficient);mask=eigenvalues>0
    potential[mask]=-coefficient[mask]/eigenvalues[mask]
    phi=idctn(potential,type=2,norm='ortho')
    jx=np.zeros((n+1,n),np.float64);jy=np.zeros((n,n+1),np.float64)
    jx[1:-1]=n*(phi[1:]-phi[:-1]);jy[:,1:-1]=n*(phi[:,1:]-phi[:,:-1])
    div=n*(jx[1:]-jx[:-1]+jy[:,1:]-jy[:,:-1])
    np.testing.assert_allclose(div,field-mean,rtol=2e-12,atol=2e-12*max(1.,float(field.max())))
    assert np.all(jx[[0,-1]]==0) and np.all(jy[:,[0,-1]]==0)
    face_x=(field[1:]+field[:-1])*.5;face_y=(field[:,1:]+field[:,:-1])*.5
    # Every face density lies between its initial value and the field mean.
    maximum=max(float(np.max(abs(jx[1:-1])/np.minimum(face_x,mean))),
        float(np.max(abs(jy[:,1:-1])/np.minimum(face_y,mean))))
    return dict(field=field,mean=mean,flux_x=jx,flux_y=jy,initial_face_x=face_x,initial_face_y=face_y,
        maximum_velocity_bound=maximum,divergence_max_error=float(abs(div-(field-mean)).max()))


def velocity(prepared,time):
    assert 0<=time<=1
    n=len(prepared['field']);mean=prepared['mean']
    vx=np.zeros((n+1,n),np.float64);vy=np.zeros((n,n+1),np.float64)
    dx=(1-time)*prepared['initial_face_x']+time*mean
    dy=(1-time)*prepared['initial_face_y']+time*mean
    assert dx.min()>0 and dy.min()>0
    vx[1:-1]=prepared['flux_x'][1:-1]/dx;vy[:,1:-1]=prepared['flux_y'][:,1:-1]/dy
    return vx,vy


def transport(points,field,maximum_step=.05,cfl=.15,maximum_steps=4096):
    initial=np.asarray(points,np.float64);field=np.asarray(field,np.float64)
    assert initial.ndim==2 and initial.shape[1]==2 and len(initial)>0
    assert np.isfinite(initial).all() and np.all((initial>=0)&(initial<=1))
    assert 0<maximum_step<=1 and 0<cfl<1 and maximum_steps>0
    prepared=state(field);n=len(field)
    if np.ptp(field)==0:
        return initial.copy(),dict(steps=0,constant_field_identity=True,maximum_roundoff_clipping=0.,
            roundoff_clip_components=0,divergence_max_error=prepared['divergence_max_error'],final_time=1.)
    maximum=prepared['maximum_velocity_bound'];assert maximum>0
    dt_bound=min(maximum_step,cfl/(n*maximum));time=0.;steps=0;result=initial.copy();roundoff=0.;clipped=0
    def bounded(value):
        nonlocal roundoff,clipped
        error=max(0.,float(-value.min()),float(value.max()-1.))
        assert error<=1e-12,('linear flow step left closed computational box',error)
        roundoff=max(roundoff,error);clipped+=int(((value<0)|(value>1)).sum())
        return np.clip(value,0,1)
    current=velocity(prepared,0.)
    while time<1.:
        dt=min(dt_bound,1.-time)
        middle=velocity(prepared,min(1.,time+dt*.5));last=velocity(prepared,min(1.,time+dt))
        k1=speed(current,result);k2=speed(middle,bounded(result+k1*(dt*.5)))
        k3=speed(middle,bounded(result+k2*(dt*.5)));k4=speed(last,bounded(result+k3*dt))
        result=bounded(result+(k1+2*k2+2*k3+k4)*(dt/6))
        time+=dt;steps+=1;current=last
        assert steps<=maximum_steps,('linear flow step bound',steps)
    return result,dict(steps=steps,constant_field_identity=False,maximum_roundoff_clipping=roundoff,
        roundoff_clip_components=clipped,maximum_step=maximum_step,cfl=cfl,maximum_velocity_bound=maximum,
        divergence_max_error=prepared['divergence_max_error'],final_time=time)
