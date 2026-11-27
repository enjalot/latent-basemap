"""Synthetic change-of-variables and invertibility checks before R35 outcomes."""
from .common import *
from . import composed_density_transport_core as core
from . import qualify_triangular_density_transport as prior
import numpy as np

QUAL=ROOT/'reports/composed-density-transport-core-qualification-v1.json'


def run():
    q=read(prior.QUAL);assert q['status']=='passed' and q['core']==bind(core.triangular.__file__)
    rng=np.random.default_rng(35025);points=rng.uniform(.001,.999,(512,2))
    boundary=np.vstack([np.c_[np.zeros(11),np.linspace(0,1,11)],np.c_[np.ones(11),np.linspace(0,1,11)],
        np.c_[np.linspace(0,1,11),np.zeros(11)],np.c_[np.linspace(0,1,11),np.ones(11)]])
    allpoints=np.r_[points,boundary];partial_errors=[];roundtrip_errors=[];fd_errors=[];residual_errors=[];cases=0
    nodes=np.array([0.,.13,.48,.77,1.]);x,y=np.meshgrid(nodes,nodes,indexing='ij')
    state=core.triangular.prepare_nodes(nodes,1+.7*x+.4*y+.28*x*y)
    for fraction in [0.,.25,.5,.75,1.]:
        actual=core.partial_forward(allpoints,state,fraction)
        expected=(1-fraction)*allpoints+fraction*core.triangular.forward_prepared(allpoints,state)
        np.testing.assert_allclose(actual,expected,rtol=0,atol=3e-16)
        back=core.partial_inverse(actual,state,fraction);partial_errors.append(float(abs(back-allpoints).max()))
        np.testing.assert_allclose(back,allpoints,rtol=0,atol=1e-15)
        jac=core.partial_jacobian(points,state,fraction);assert (jac[:,0,0]>0).all() and (jac[:,1,1]>0).all()
    np.testing.assert_array_equal(core.partial_forward(points,state,0),points)
    np.testing.assert_array_equal(core.partial_inverse(points,state,0),points)
    np.testing.assert_array_equal(core.partial_forward(points,state,1),core.triangular.forward_prepared(points,state))
    np.testing.assert_array_equal(core.partial_inverse(points,state,1),core.triangular.inverse_prepared(points,state))
    for n in [4,16,48]:
        for contrast in [.15,.7,2.]:
            field=np.exp(np.clip(rng.normal(0,contrast,(n,n)),-4,4))
            for order in ['xy','yx']:
                state=core.prepare(field,order);value,receipt=core.transport(allpoints,field,order)
                np.testing.assert_array_equal(value,core.forward_prepared(allpoints,state))
                back=core.inverse_prepared(value,state);roundtrip_errors.append(float(abs(back-allpoints).max()))
                np.testing.assert_allclose(back,allpoints,rtol=0,atol=3e-12)
                assert ((value>=0)&(value<=1)).all() and receipt['minimum_jacobian_bound']>0
                for sl,axis,expected in [(slice(-44,-33),0,0),(slice(-33,-22),0,1),(slice(-22,-11),1,0),(slice(-11,None),1,1)]:
                    np.testing.assert_allclose(value[sl,axis],expected,rtol=0,atol=3e-15)
                np.testing.assert_array_equal(value,core.transport(allpoints[::-1],field,order)[0][::-1])
                for index in [0,256,len(allpoints)-1]:
                    np.testing.assert_array_equal(value[index],core.transport(allpoints[index:index+1],field,order)[0][0])
                transposed=core.transport(allpoints[:,::-1],field.T,'yx' if order=='xy' else 'xy')[0][:,::-1]
                np.testing.assert_array_equal(value,transposed)
                centers=(np.arange(n)+.5)/n;xx,yy=np.meshgrid(centers,centers,indexing='ij');z=np.c_[xx.ravel(),yy.ravel()]
                source=core.partial_inverse(core.oriented_points(z,order),state['first'])
                np.testing.assert_allclose(core.partial_forward(source,state['first']),core.oriented_points(z,order),rtol=0,atol=3e-15)
                density=core.triangular.components(source,state['first'])['density']
                determinant=np.linalg.det(core.partial_jacobian(source,state['first']))
                error=float(abs(state['residual_field'].ravel()*determinant-density).max());residual_errors.append(error)
                np.testing.assert_allclose(state['residual_field'].ravel()*determinant,density,rtol=1e-15,atol=1e-15)
                jac=core.jacobian_prepared(points,state);det=np.linalg.det(jac)
                assert (det>=state['minimum_jacobian_bound']-1e-12).all() and (det<=state['maximum_jacobian_bound']+1e-12).all()
                # Independent finite differences are restricted away from both maps' derivative knots.
                if contrast<=.7:
                    middle=core.original_points(core.partial_forward(core.oriented_points(points,order),state['first']),order)
                    distance1=np.min(abs(points[:,:,None]-state['first']['nodes'][None,None,:]),axis=(1,2))
                    distance2=np.min(abs(middle[:,:,None]-state['second']['nodes'][None,None,:]),axis=(1,2))
                    eligible=(distance1>1e-4)&(distance2>1e-4);p=points[eligible];assert len(p)>400
                    fd=np.empty((len(p),2,2));eps=1e-7
                    for j in range(2):
                        plus=p.copy();minus=p.copy();plus[:,j]+=eps;minus[:,j]-=eps
                        fd[:,:,j]=(core.forward_prepared(plus,state)-core.forward_prepared(minus,state))/(plus[:,j]-minus[:,j])[:,None]
                    expected=core.jacobian_prepared(p,state);fd_errors.append(float(abs(fd-expected).max()))
                    np.testing.assert_allclose(fd,expected,rtol=2e-8,atol=1e-8);assert (np.linalg.det(fd)>0).all()
                cases+=1
    for order in ['xy','yx']:
        value,receipt=core.transport(allpoints,np.full((48,48),3.75),order)
        np.testing.assert_array_equal(value,allpoints);np.testing.assert_array_equal(core.inverse(value,np.full((48,48),3.75),order),allpoints)
        assert receipt['constant_field_identity'] and receipt['residual_relative_mass_error']==0
    refinement=[]
    def smooth(n):
        c=(np.arange(n)+.5)/n;x,y=np.meshgrid(c,c,indexing='ij')
        return 1+.3*x+.35*np.sin(2*np.pi*x)*np.sin(np.pi*y)
    for order in ['xy','yx']:
        reference=core.transport(points,smooth(128),order)[0];values=[]
        for n in [16,32,64]:
            value,receipt=core.transport(points,smooth(n),order)
            values.append(dict(grid=n,maximum_map_difference_from_grid128=float(abs(value-reference).max()),
                residual_relative_mass_error=receipt['residual_relative_mass_error']))
        assert values[-1]['maximum_map_difference_from_grid128']<values[0]['maximum_map_difference_from_grid128']
        assert values[-1]['residual_relative_mass_error']<values[0]['residual_relative_mass_error']
        refinement.append(dict(order=order,values=values,scope='One smooth positive manufactured field; no general convergence order inferred.'))
    invalid=[lambda:core.transport(points,np.zeros((4,4))),lambda:core.transport(points,np.ones((4,5))),
        lambda:core.transport(points,np.ones((4,4)),'average'),lambda:core.partial_inverse(points,state['first'],-.1),
        lambda:core.transport(np.array([[1.01,.2]]),np.ones((4,4)))]
    for fn in invalid:prior.rejected(fn)
    immutable(QUAL,dict(status='passed',source=bind(Path(__file__)),core=bind(core.__file__),
        triangular_core=bind(core.triangular.__file__),triangular_qualification=bind(prior.QUAL),
        maximum_partial_inverse_error=max(partial_errors),maximum_composed_inverse_error=max(roundtrip_errors),
        maximum_composed_jacobian_fd_error=max(fd_errors),maximum_residual_pushforward_identity_error=max(residual_errors),
        random_field_order_cases=cases,partial_alpha_endpoints_verified=True,closed_walls_and_constant_identity=True,
        axis_transpose_and_independent_requests_bitwise_equal=True,positive_chain_jacobian_and_bounds_verified=True,
        residual_formula_independently_recomputed_using_matrix_determinants=True,smooth_field_refinement=refinement,
        invalid_inputs_rejected=len(invalid),no_actual_composed_coordinates_or_query_truth_opened=True,completed_utc=now()))
    print('R35 composed core qualified:',cases,'random field/order cases; inverse, Jacobian, residual mass and refinement.',flush=True)


if __name__=='__main__':run()
