"""Half triangular correction followed by an opposite-order residual CDF map."""
import numpy as np
from . import triangular_density_transport_core as triangular


def fraction_checked(fraction):
    fraction=float(fraction)
    assert np.isfinite(fraction) and 0<=fraction<=1
    return fraction


def partial_forward(points,state,fraction=.5):
    points=triangular.checked_points(points);fraction=fraction_checked(fraction)
    if fraction==0:return points.copy()
    return (1-fraction)*points+fraction*triangular.forward_prepared(points,state)


def partial_jacobian(points,state,fraction=.5):
    fraction=fraction_checked(fraction)
    return (1-fraction)*np.eye(2)[None,:,:]+fraction*triangular.jacobian_prepared(points,state)


def partial_inverse(points,state,fraction=.5):
    target=triangular.checked_points(points);fraction=fraction_checked(fraction)
    if fraction==0:return target.copy()
    if fraction==1:return triangular.inverse_prepared(target,state)
    nodes=state['nodes'];m=state['marginal'];total=state['total']
    cx=(1-fraction)*nodes+fraction*state['cumulative_x']/total
    dx_density=(1-fraction)+fraction*m/total
    i=np.clip(np.searchsorted(cx,target[:,0],side='right')-1,0,len(nodes)-2)
    hx=nodes[i+1]-nodes[i]
    dx=triangular.invert_interval(dx_density[i],dx_density[i+1],hx,target[:,0]-cx[i])
    x=nodes[i]+dx;alpha=dx/hx
    cy=state['cumulative_y'][i]+alpha[:,None]*(state['cumulative_y'][i+1]-state['cumulative_y'][i])
    marginal=cy[:,-1]
    conditional=(1-fraction)*nodes[None,:]+fraction*cy/marginal[:,None]
    j=np.clip((conditional<=target[:,1,None]).sum(1)-1,0,len(nodes)-2);hy=nodes[j+1]-nodes[j]
    f=state['density'];low=f[i,j]+alpha*(f[i+1,j]-f[i,j]);high=f[i,j+1]+alpha*(f[i+1,j+1]-f[i,j+1])
    low=(1-fraction)+fraction*low/marginal;high=(1-fraction)+fraction*high/marginal
    dy=triangular.invert_interval(low,high,hy,target[:,1]-conditional[np.arange(len(j)),j])
    return np.clip(np.c_[x,nodes[j]+dy],0,1)


def oriented_points(points,order):
    assert order in ['xy','yx']
    points=triangular.checked_points(points)
    return points if order=='xy' else points[:,::-1]


def original_points(points,order):
    return points if order=='xy' else points[:,::-1].copy()


def original_jacobian(jac,order):
    return jac if order=='xy' else jac[:,::-1,::-1].copy()


def prepare(field,order='xy'):
    assert order in ['xy','yx'];field=np.asarray(field,np.float64)
    first=triangular.prepare(field if order=='xy' else field.T)
    n=len(field);centers=(np.arange(n)+.5)/n
    xx,yy=np.meshgrid(centers,centers,indexing='ij');z=np.c_[xx.ravel(),yy.ravel()]
    if np.ptp(field)==0:
        residual=field.copy()
    else:
        source=partial_inverse(oriented_points(z,order),first,.5)
        density=triangular.components(source,first)['density']
        jac=partial_jacobian(source,first,.5)
        determinant=jac[:,0,0]*jac[:,1,1]
        assert np.isfinite(determinant).all() and (determinant>0).all()
        residual=(density/determinant).reshape(n,n)
    assert np.isfinite(residual).all() and (residual>0).all()
    second_order='yx' if order=='xy' else 'xy'
    second=triangular.prepare(residual if second_order=='xy' else residual.T)
    m=first['marginal'];f=first['density'];a=.5
    lower=((1-a)+a*m.min()/first['total'])*((1-a)+a*f.min()/m.max())
    upper=((1-a)+a*m.max()/first['total'])*((1-a)+a*f.max()/m.min())
    return dict(first=first,second=second,first_order=order,second_order=second_order,
        fraction=a,residual_field=residual,constant_field_identity=bool(np.ptp(field)==0),
        residual_relative_mass_error=abs(second['total']/first['total']-1),
        minimum_jacobian_bound=float(lower*residual.min()/second['total']),
        maximum_jacobian_bound=float(upper*residual.max()/second['total']))


def forward_prepared(points,state):
    points=triangular.checked_points(points)
    if state['constant_field_identity']:return points.copy()
    middle=original_points(partial_forward(oriented_points(points,state['first_order']),state['first'],state['fraction']),state['first_order'])
    return original_points(triangular.forward_prepared(oriented_points(middle,state['second_order']),state['second']),state['second_order'])


def inverse_prepared(points,state):
    points=triangular.checked_points(points)
    if state['constant_field_identity']:return points.copy()
    middle=original_points(triangular.inverse_prepared(oriented_points(points,state['second_order']),state['second']),state['second_order'])
    return original_points(partial_inverse(oriented_points(middle,state['first_order']),state['first'],state['fraction']),state['first_order'])


def jacobian_prepared(points,state):
    points=triangular.checked_points(points)
    if state['constant_field_identity']:return np.broadcast_to(np.eye(2),(len(points),2,2)).copy()
    oriented=oriented_points(points,state['first_order'])
    middle=original_points(partial_forward(oriented,state['first'],state['fraction']),state['first_order'])
    first=original_jacobian(partial_jacobian(oriented,state['first'],state['fraction']),state['first_order'])
    second=original_jacobian(triangular.jacobian_prepared(oriented_points(middle,state['second_order']),state['second']),state['second_order'])
    return second@first


def transport(points,field,order='xy'):
    state=prepare(field,order);points=triangular.checked_points(points)
    if state['constant_field_identity']:
        result=points.copy();roundoff=0.
    else:
        oriented=oriented_points(points,order)
        first,err1=triangular.forward_prepared(oriented,state['first'],return_clipping=True)
        middle=original_points(.5*oriented+.5*first,order)
        result,err2=triangular.forward_prepared(oriented_points(middle,state['second_order']),state['second'],return_clipping=True)
        result=original_points(result,state['second_order']);roundoff=max(.5*err1,err2)
    return result,dict(steps=0 if state['constant_field_identity'] else 2,
        constant_field_identity=state['constant_field_identity'],order=order+state['second_order'],
        construction='half_triangular_then_opposite_residual_CDF',first_fraction=.5,
        integrated_field_mass=state['first']['total'],integrated_residual_field_mass=state['second']['total'],
        residual_relative_mass_error=state['residual_relative_mass_error'],
        minimum_jacobian_bound=state['minimum_jacobian_bound'],maximum_jacobian_bound=state['maximum_jacobian_bound'],
        maximum_roundoff_clipping=roundoff,residual_field_range=[float(state['residual_field'].min()),float(state['residual_field'].max())],
        work_unit='Two composed map evaluations plus residual field construction; not RK4 steps.',
        discretization='Positive residual sampled at original cell centers and reconstructed bilinearly; mass discrepancy retained before normalization.')


def inverse(points,field,order='xy'):
    return inverse_prepared(points,prepare(field,order))
