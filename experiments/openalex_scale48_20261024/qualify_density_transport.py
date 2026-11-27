"""Independent numerical fixtures for the candidate density transport core."""
from .common import *
from . import density_transport_core as core
import numpy as np
import time

QUAL=ROOT/'reports/density-transport-qualification-v1.json'


def run():
    start=time.monotonic();rng=np.random.default_rng(290125)
    source=rng.normal(size=(96,13)).astype(np.float32);source[7]=source[8]
    diff=source[:,None]-source[None,:];sq=np.sum(diff*diff,axis=2,dtype=np.float32)
    np.fill_diagonal(sq,np.inf);near=np.argsort(sq,axis=1,kind='stable')[:,:15]
    expected=np.sqrt(np.take_along_axis(sq,near,axis=1).astype(np.float64)).mean(1)
    np.testing.assert_array_equal(core.source_edge_radius(source,near),expected)
    points=rng.uniform(.03,.97,size=(96,2));points[7]=points[8]
    distance=np.linalg.norm(points[:,None]-points[None,:],axis=2);np.fill_diagonal(distance,np.inf)
    expected=np.sort(distance,axis=1)[:,:15].mean(1)
    np.testing.assert_allclose(core.map_radius(points),expected,rtol=0,atol=1e-15)
    assert np.isfinite(core.finite_log_radius(np.zeros(16))[0]).all()
    factor,uniform,detail=core.owner_factors([1,2,4],[2,2,2],[10,20,30])
    assert (np.diff(factor)>0).all() and factor.min()>=.5 and factor.max()<=1
    np.testing.assert_allclose(np.average(np.log(factor),weights=[10,20,30]),np.log(uniform[0]),rtol=0,atol=1e-15)
    scaled=core.homothety(points,[0,0],[1,1],.63)
    np.testing.assert_allclose(np.linalg.norm(scaled[:,None]-scaled[None,:],axis=2),
        .63*np.linalg.norm(points[:,None]-points[None,:],axis=2),rtol=0,atol=3e-16)
    np.testing.assert_array_equal(core.homothety(points,[0,0],[1,1],1),points)
    scalar=np.zeros((8,8));values=rng.uniform(.2,2,len(points))
    for p,value in zip(points,values):
        xy=np.clip(p*8-.5,0,7);lo=np.minimum(np.floor(xy).astype(int),6);f=xy-lo
        for i in [0,1]:
            for j in [0,1]:scalar[lo[0]+i,lo[1]+j]+=value*(f[0] if i else 1-f[0])*(f[1] if j else 1-f[1])
    deposit_error=float(abs(core.deposit(points,values,8)-scalar).max())
    np.testing.assert_allclose(core.deposit(points,values,8),scalar,rtol=0,atol=1e-14)
    radii=core.map_radius(points)
    field,_=core.density_field(points,radii,radii)
    np.testing.assert_array_equal(field,np.ones((48,48)))
    out,detail0=core.transport(points,field);np.testing.assert_array_equal(out,points)
    zero,_=core.density_field(points,rng.uniform(.01,.3,len(points)),radii,strength=0)
    np.testing.assert_array_equal(zero,field)
    density=rng.uniform(.3,2,(12,12));coefficient,eigen=core.spectral_state(density)
    padded=np.pad(density,1,mode='edge')
    laplacian=12**2*(padded[2:,1:-1]+padded[:-2,1:-1]+padded[1:-1,2:]+padded[1:-1,:-2]-4*density)
    from scipy.fft import idctn
    np.testing.assert_allclose(idctn(-coefficient*eigen,type=2,norm='ortho'),laplacian,rtol=1e-12,atol=1e-10)
    for t in [0,.0001,.01,.1,2]:
        evolved=core.heat(coefficient,eigen,t)
        np.testing.assert_allclose(evolved.mean(),density.mean(),rtol=0,atol=1e-14)
        assert evolved.min()>=density.min()-1e-12 and evolved.max()<=density.max()+1e-12
        vx,vy=core.velocity(evolved)
        assert not vx[[0,-1]].any() and not vy[:,[0,-1]].any()
    size=48;x=(np.arange(size)+.5)/size
    rho=np.broadcast_to(1+.3*np.cos(np.pi*x[:,None]),(size,size)).copy()
    probes=rng.uniform(0,1,size=(128,2));probes=np.vstack([probes,[[0,.23],[1,.43],[.17,0],[.87,1],[0,0],[1,1]]])
    one,one_detail=core.transport(probes,rho)
    expected=probes.copy();expected[:,0]+=.3*np.sin(np.pi*probes[:,0])/np.pi
    error=float(abs(one-expected).max());assert error<.0003,error
    np.testing.assert_allclose(one[:,1],probes[:,1],rtol=0,atol=1e-14)
    def smooth(n):
        v=(np.arange(n)+.5)/n
        return 1+.3*np.cos(np.pi*v[:,None])*np.cos(np.pi*v[None,:])+.1*np.cos(2*np.pi*v[:,None])
    rho=smooth(48);output,detail2=core.transport(probes,rho)
    order=rng.permutation(len(probes));reversed_out,_=core.transport(probes[order],rho)
    np.testing.assert_array_equal(reversed_out,output[order])
    transposed,_=core.transport(probes[:,::-1],rho.T)
    transpose_error=float(abs(transposed-output[:,::-1]).max())
    np.testing.assert_allclose(transposed,output[:,::-1],rtol=0,atol=1e-12)
    fine,_=core.transport(probes,smooth(96));refinement=float(abs(fine-output).max());assert refinement<.0004,refinement
    assert np.all((output>=0)&(output<=1))
    for column in [0,1]:
        for edge in [0,1]:
            mask=probes[:,column]==edge;np.testing.assert_array_equal(output[mask,column],probes[mask,column])
    grid=np.linspace(0,1,17);mesh=np.stack(np.meshgrid(grid,grid,indexing='ij'),axis=-1)
    moved,mesh_detail=core.transport(mesh.reshape(-1,2),rho);moved=moved.reshape(mesh.shape)
    cross=lambda a,b:a[...,0]*b[...,1]-a[...,1]*b[...,0]
    a=cross(moved[1:,:-1]-moved[:-1,:-1],moved[:-1,1:]-moved[:-1,:-1])
    b=cross(moved[:-1,1:]-moved[1:,1:],moved[1:,:-1]-moved[1:,1:])
    assert a.min()>0 and b.min()>0
    immutable(QUAL,dict(status='passed',source=bind(Path(__file__)),core=bind(core.__file__),
        source_radius_dense_float32_oracle=True,map_radius_dense_self_excluding_oracle=True,
        zero_radius_floor_is_training_target_only=True,homothety_distance_scaling_and_identity=True,
        matched_geometric_mean_control=True,bilinear_deposition_scalar_oracle=True,
        bilinear_scalar_vector_reduction_max_error=deposit_error,
        identical_radius_fields_and_zero_strength_are_exact_identity=True,
        heat_generator_replays_finite_volume_Neumann_Laplacian=True,
        heat_mass_and_minmax_principle=True,zero_normal_wall_velocity=True,
        one_dimensional_analytic_CDF_max_error=error,grid48_to96_max_difference=refinement,
        input_permutation_bitwise=True,transpose_equivariance=True,transpose_max_error=transpose_error,
        wall_and_corner_points_preserved=True,
        minimum_oriented_mesh_triangle_area=float(min(a.min(),b.min())),
        fixtures_transport_details=[one_detail,detail2,mesh_detail],
        limitation='Finite-grid smooth-fixture orientation checks are not a proof of global invertibility for every production field. Production containment and finite-step bounds remain mandatory.',
        production_data_opened=False,elapsed_seconds=time.monotonic()-start,completed_utc=now()))
    print('Density transport fixtures passed:',error,refinement,'seconds',time.monotonic()-start,flush=True)


if __name__=='__main__':run()
