"""Manufactured solutions and conservative fixed-wall transport qualification."""
from .common import *
from . import linear_density_flow_core as core
from . import density_transport_core as inherited
import numpy as np

QUAL=ROOT/'reports/linear-density-flow-core-qualification-v1.json'


def run():
    rng=np.random.default_rng(32025);fixtures=[]
    points=np.c_[np.tile(np.linspace(0,1,257),3),np.repeat([0.,.5,1.],257)]
    for n in [8,16,32,48,64]:
        x=(np.arange(n)+.5)/n
        field=1+.2*np.cos(np.pi*x[:,None])*np.cos(2*np.pi*x[None,:])
        s=core.state(field)
        assert np.all(s['flux_x'][[0,-1]]==0) and np.all(s['flux_y'][:,[0,-1]]==0)
        for time in [0,.1,.5,.9,1.]:
            vx,vy=core.velocity(s,time)
            assert max(abs(vx).max(),abs(vy).max())<=s['maximum_velocity_bound']*(1+1e-14)
            assert np.all(vx[[0,-1]]==0) and np.all(vy[:,[0,-1]]==0)
        fixtures.append(dict(size=n,divergence_max_error=s['divergence_max_error'],zero_wall_flux=True,all_time_velocity_bound=True))
        for constant in [1.,.125,8.]:
            actual,receipt=core.transport(points,np.full((n,n),constant))
            np.testing.assert_array_equal(actual,points);assert receipt['steps']==0
    errors=[]
    a=.35;expected=points.copy();expected[:,0]+=a*np.sin(np.pi*points[:,0])/np.pi
    for n in [16,32,64]:
        field=np.broadcast_to((1+a*np.cos(np.pi*(np.arange(n)+.5)/n))[:,None],(n,n)).copy()
        actual,receipt=core.transport(points,field)
        error=float(abs(actual-expected).max());errors.append(error)
        assert np.all((actual>=0)&(actual<=1)) and receipt['maximum_roundoff_clipping']<=1e-12
        np.testing.assert_allclose(actual[:,1],points[:,1],rtol=0,atol=2e-14)
        assert (np.diff(actual[:257,0])>0).all()
        np.testing.assert_allclose(actual[[0,256]],points[[0,256]],rtol=0,atol=2e-14)
    assert errors[-1]<.0002 and all(b<a*.45 for a,b in zip(errors,errors[1:])),errors
    n=48;centers=(np.arange(n)+.5)/n
    field=1+.25*np.cos(np.pi*centers[:,None])*np.cos(np.pi*centers[None,:])
    sample=np.r_[rng.uniform(0,1,(47,2)),[[0,0],[0,1],[1,0],[1,1],[0,.37],[1,.63],[.31,0],[.77,1]]]
    value,info=core.transport(sample,field);reverse,rinfo=core.transport(sample[::-1],field)
    np.testing.assert_array_equal(value,reverse[::-1]);assert info==rinfo
    for i in [0,23,46,47,54]:
        single,receipt=core.transport(sample[i:i+1],field)
        np.testing.assert_array_equal(single[0],value[i]);assert receipt['steps']==info['steps']
    fine,_=core.transport(sample,field,maximum_step=.005,cfl=.075)
    tightened_error=float(abs(value-fine).max());assert tightened_error<2e-6,tightened_error
    for invalid in [np.zeros((8,8)),np.full((8,8),-1.),np.full((8,8),np.nan),np.ones((8,9))]:
        try:core.transport(sample,invalid)
        except AssertionError:pass
        else:raise AssertionError('Invalid field accepted')
    grid=np.stack(np.meshgrid(np.linspace(0,1,33),np.linspace(0,1,33),indexing='ij'),axis=2)
    warped,_=core.transport(grid.reshape(-1,2),field);warped=warped.reshape(grid.shape)
    u=warped[1:,:-1]-warped[:-1,:-1];v=warped[:-1,1:]-warped[:-1,:-1]
    lower=u[:,:,0]*v[:,:,1]-u[:,:,1]*v[:,:,0]
    u=warped[:-1,1:]-warped[1:,1:];v=warped[1:,:-1]-warped[1:,1:]
    upper=u[:,:,0]*v[:,:,1]-u[:,:,1]*v[:,:,0]
    assert min(lower.min(),upper.min())>0
    immutable(QUAL,dict(status='passed',source=bind(Path(__file__)),core=bind(core.__file__),inherited=bind(inherited.__file__),
        finite_volume_fixtures=fixtures,constant_field_bitwise_identity=True,
        manufactured_density='rho0(x,y)=1+.35*cos(pi*x); exact continuum final map X=x+.35*sin(pi*x)/pi,Y=y',
        manufactured_grid_sizes=[16,32,64],maximum_coordinate_errors=errors,refinement_error_ratio_below=.45,
        manufactured_monotonicity_and_endpoint_checks=True,tighter_integration_max_difference=tightened_error,
        single_and_reversed_request_bitwise_replay=True,closed_wall_and_positive_density_checks=True,
        nonpositive_nonfinite_and_nonsquare_fields_rejected=True,
        smooth_fixture_minimum_oriented_triangle_area=float(min(lower.min(),upper.min())),
        scope='Analytic and discrete consistency checks; sampled positive cell orientations do not prove global invertibility for every production field.',
        no_actual_reference_or_query_outcome_opened=True,completed_utc=now()))
    print('R32 linear flow core qualified',errors,'tighter RK4 difference',tightened_error,flush=True)


if __name__=='__main__':run()
