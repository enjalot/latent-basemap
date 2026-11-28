"""Analytic CDF, Jacobian, inverse and containment checks before R34 outcomes."""
from .common import *
from . import triangular_density_transport_core as core
import numpy as np

QUAL=ROOT/'reports/triangular-density-transport-core-qualification-v1.json'


def rejected(function):
    try:function()
    except (AssertionError,ValueError,IndexError):return
    raise AssertionError('invalid fixture accepted')


def run():
    rng=np.random.default_rng(34025);points=rng.uniform(.001,.999,(2048,2))
    boundary=np.vstack([np.c_[np.zeros(11),np.linspace(0,1,11)],np.c_[np.ones(11),np.linspace(0,1,11)],
        np.c_[np.linspace(0,1,11),np.zeros(11)],np.c_[np.linspace(0,1,11),np.ones(11)]])
    for order in ['xy','yx']:
        value,receipt=core.transport(np.r_[points,boundary],np.full((48,48),3.75),order)
        np.testing.assert_array_equal(value,np.r_[points,boundary]);assert receipt['constant_field_identity']
    nodes=np.array([0.,.13,.48,.77,1.]);x,y=np.meshgrid(nodes,nodes,indexing='ij')
    maxima=[];inverse_errors=[];jacobian_errors=[]
    for a,b,c in [(.7,.4,.28),(.3,-.2,.5),(-.2,.6,-.1),(0.,0.,.8)]:
        state=core.prepare_nodes(nodes,1+a*x+b*y+c*x*y)
        px,py=points.T;total=1+a/2+b/2+c/4
        marginal=1+b/2+(a+c/2)*px
        expected=np.c_[((1+b/2)*px+.5*(a+c/2)*px*px)/total,
            ((1+a*px)*py+.5*(b+c*px)*py*py)/marginal]
        actual=core.forward_prepared(points,state);error=float(abs(actual-expected).max());maxima.append(error)
        np.testing.assert_allclose(actual,expected,rtol=0,atol=5e-16)
        back=core.inverse_prepared(actual,state);inverse_errors.append(float(abs(back-points).max()))
        np.testing.assert_allclose(back,points,rtol=0,atol=8e-16)
        jac=core.jacobian_prepared(points,state);det=np.linalg.det(jac)
        density=1+a*px+b*py+c*px*py
        np.testing.assert_allclose(det,density/total,rtol=2e-15,atol=3e-16);assert (det>0).all()
        analytic=np.zeros_like(jac);analytic[:,0,0]=marginal/total;analytic[:,1,1]=density/marginal
        integral=(1+a*px)*py+.5*(b+c*px)*py*py
        analytic[:,1,0]=((a*py+.5*c*py*py)*marginal-integral*(a+c/2))/(marginal*marginal)
        np.testing.assert_allclose(jac,analytic,rtol=0,atol=2e-15)
        # Polynomial density is globally bilinear, so derivatives agree across knots too.
        eps=1e-6;fd=np.empty_like(jac)
        for j in range(2):
            plus=points.copy();minus=points.copy();plus[:,j]+=eps;minus[:,j]-=eps
            fd[:,:,j]=(core.forward_prepared(plus,state)-core.forward_prepared(minus,state))/(plus[:,j]-minus[:,j])[:,None]
        jacobian_errors.append(float(abs(fd-jac).max()));np.testing.assert_allclose(fd,jac,rtol=0,atol=4e-10)
    random_roundtrip=[];mass_errors=[];transpose_cases=0
    for n in [4,16,48]:
        for contrast in [.15,1.,3.]:
            field=np.exp(np.clip(rng.normal(0,contrast,(n,n)),-5,5))
            state=core.prepare(field);mass_errors.append(abs(state['total']-field.mean()))
            for order in ['xy','yx']:
                allpoints=np.r_[points,boundary];value,receipt=core.transport(allpoints,field,order)
                back=core.inverse(value,field,order);error=float(abs(back-allpoints).max());random_roundtrip.append(error)
                np.testing.assert_allclose(back,allpoints,rtol=0,atol=3e-12)
                assert ((value>=0)&(value<=1)).all() and receipt['minimum_jacobian_bound']>0
                np.testing.assert_allclose(value[-44:-33,0],0,rtol=0,atol=2e-15)
                np.testing.assert_allclose(value[-33:-22,0],1,rtol=0,atol=2e-15)
                np.testing.assert_allclose(value[-22:-11,1],0,rtol=0,atol=2e-15)
                np.testing.assert_allclose(value[-11:,1],1,rtol=0,atol=2e-15)
                reverse=core.transport(allpoints[::-1],field,order)[0][::-1];np.testing.assert_array_equal(value,reverse)
                for index in [0,1024,len(allpoints)-1]:np.testing.assert_array_equal(value[index],core.transport(allpoints[index:index+1],field,order)[0][0])
                transposed=core.transport(allpoints[:,::-1],field.T,'yx' if order=='xy' else 'xy')[0][:,::-1]
                np.testing.assert_array_equal(value,transposed);transpose_cases+=1
    field=np.exp(rng.normal(0,.7,(48,48)));state=core.prepare(field)
    # Avoid derivative knots and use an independent finite-difference determinant.
    eligible=np.min(abs(points[:,:,None]-state['nodes'][None,None,:]),axis=(1,2))>1e-5
    q=points[eligible];jac=core.jacobian_prepared(q,state);fd=np.empty_like(jac);eps=1e-7
    for j in range(2):
        plus=q.copy();minus=q.copy();plus[:,j]+=eps;minus[:,j]-=eps
        fd[:,:,j]=(core.forward_prepared(plus,state)-core.forward_prepared(minus,state))/(plus[:,j]-minus[:,j])[:,None]
    np.testing.assert_allclose(fd,jac,rtol=0,atol=7e-9)
    np.testing.assert_allclose(np.linalg.det(jac),core.components(q,state)['density']/state['total'],rtol=2e-15,atol=3e-15)
    assert (np.linalg.det(fd)>0).all()
    rejected(lambda:core.transport(points,np.zeros((4,4))))
    rejected(lambda:core.transport(points,np.ones((4,5))))
    rejected(lambda:core.transport(points,np.full((4,4),np.nan)))
    rejected(lambda:core.transport(np.array([[-.01,.2]]),field))
    rejected(lambda:core.transport(points,field,'average'))
    rejected(lambda:core.prepare_nodes([0,.5,.5,1],np.ones((4,4))))
    # Separable product densities commute exactly in mathematics; test both numerical orders.
    coords=(np.arange(48)+.5)/48;separable=(1+.3*coords[:,None])*(1+.4*coords[None,:])
    xy=core.transport(points,separable,'xy')[0];yx=core.transport(points,separable,'yx')[0]
    np.testing.assert_allclose(xy,yx,rtol=0,atol=9e-16)
    immutable(QUAL,dict(status='passed',source=bind(Path(__file__)),core=bind(core.__file__),
        analytic_positive_bilinear_densities=4,maximum_analytic_coordinate_error=max(maxima),
        maximum_analytic_inverse_error=max(inverse_errors),maximum_analytic_jacobian_fd_error=max(jacobian_errors),
        random_field_inverse_cases=len(random_roundtrip),maximum_random_inverse_error=max(random_roundtrip),
        maximum_cell_field_mass_error=max(mass_errors),axis_transpose_bitwise_cases=transpose_cases,
        constant_identity_and_closed_boundaries=True,single_reversed_requests_bitwise_equal=True,
        positive_analytic_and_independent_fd_jacobians=True,random_field_fd_queries=len(q),
        separable_orders_agree=True,invalid_inputs_rejected=6,
        mathematical_scope='Positive bilinear density has a triangular continuous bijection with positive diagonal derivatives; derivative knots use one-sided pieces. Final world upper-endpoint insetting remains a separate FP64 ownership convention.',
        no_real_data_or_query_truth_opened=True,completed_utc=now()))
    print('R34 CDF core qualified: analytic maps, positive Jacobians, inverse roundtrips and boundary/axis checks.',flush=True)


if __name__=='__main__':run()
