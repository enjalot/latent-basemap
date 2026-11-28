"""Continuous triangular CDF maps of positive bilinear tile correction fields."""
import numpy as np


def prepare_nodes(nodes,values):
    nodes=np.asarray(nodes,np.float64);values=np.asarray(values,np.float64)
    assert nodes.ndim==1 and len(nodes)>=2 and nodes[0]==0 and nodes[-1]==1
    assert np.isfinite(nodes).all() and (np.diff(nodes)>0).all()
    assert values.shape==(len(nodes),len(nodes)) and np.isfinite(values).all() and (values>0).all()
    widths=np.diff(nodes)
    cumulative_y=np.c_[np.zeros(len(nodes)),np.cumsum((values[:,:-1]+values[:,1:])*.5*widths[None,:],axis=1)]
    marginal=cumulative_y[:,-1]
    cumulative_x=np.r_[0.,np.cumsum((marginal[:-1]+marginal[1:])*.5*widths)]
    total=float(cumulative_x[-1]);assert total>0 and np.isfinite(total)
    assert (np.diff(cumulative_x)>0).all() and (np.diff(cumulative_y,axis=1)>0).all()
    return dict(nodes=nodes.copy(),density=values.copy(),widths=widths,marginal=marginal,
        cumulative_y=cumulative_y,cumulative_x=cumulative_x,total=total)


def prepare(field):
    field=np.asarray(field,np.float64)
    assert field.ndim==2 and field.shape[0]==field.shape[1] and len(field)>=4
    assert np.isfinite(field).all() and (field>0).all()
    n=len(field);nodes=np.r_[0.,(np.arange(n)+.5)/n,1.]
    state=prepare_nodes(nodes,np.pad(field,1,mode='edge'))
    # Constant edge extension gives each original cell-center value weight1/n.
    np.testing.assert_allclose(state['total'],field.mean(),rtol=4e-15,atol=0)
    return state


def checked_points(points):
    points=np.asarray(points,np.float64)
    assert points.ndim==2 and points.shape[1]==2 and len(points)>0
    assert np.isfinite(points).all() and ((points>=0)&(points<=1)).all()
    return points


def locations(values,nodes):
    i=np.clip(np.searchsorted(nodes,values,side='right')-1,0,len(nodes)-2)
    delta=values-nodes[i];width=nodes[i+1]-nodes[i]
    return i,delta,width,delta/width


def components(points,state):
    points=checked_points(points);nodes=state['nodes'];f=state['density'];m=state['marginal'];cy=state['cumulative_y']
    i,dx,hx,alpha=locations(points[:,0],nodes);j,dy,hy,beta=locations(points[:,1],nodes)
    mx=m[i]+alpha*(m[i+1]-m[i])
    integral_x=state['cumulative_x'][i]+m[i]*dx+.5*(m[i+1]-m[i])*dx*alpha
    low=f[i,j]+alpha*(f[i+1,j]-f[i,j]);high=f[i,j+1]+alpha*(f[i+1,j+1]-f[i,j+1])
    integral_y=cy[i,j]+alpha*(cy[i+1,j]-cy[i,j])+low*dy+.5*(high-low)*dy*beta
    density=low+beta*(high-low)
    assert (mx>0).all() and (density>0).all()
    return dict(i=i,j=j,dx=dx,hx=hx,dy=dy,hy=hy,alpha=alpha,beta=beta,
        marginal=mx,integral_x=integral_x,integral_y=integral_y,density=density)


def forward_prepared(points,state,return_clipping=False):
    c=components(points,state)
    result=np.c_[c['integral_x']/state['total'],c['integral_y']/c['marginal']]
    error=max(0.,float(-result.min()),float(result.max()-1.));assert error<=1e-12
    value=np.clip(result,0.,1.)
    return (value,error) if return_clipping else value


def jacobian_prepared(points,state):
    c=components(points,state);i,j=c['i'],c['j'];f=state['density'];cy=state['cumulative_y'];m=state['marginal']
    low_dx=(f[i+1,j]-f[i,j])/c['hx'];high_dx=(f[i+1,j+1]-f[i,j+1])/c['hx']
    integral_dx=(cy[i+1,j]-cy[i,j])/c['hx']+low_dx*c['dy']+.5*(high_dx-low_dx)*c['dy']*c['beta']
    marginal_dx=(m[i+1]-m[i])/c['hx'];result=np.zeros((len(i),2,2),np.float64)
    result[:,0,0]=c['marginal']/state['total'];result[:,1,1]=c['density']/c['marginal']
    result[:,1,0]=(integral_dx*c['marginal']-c['integral_y']*marginal_dx)/np.square(c['marginal'])
    return result


def invert_interval(low,high,width,area):
    slope=(high-low)/width
    discriminant=low*low+2*slope*area
    assert np.isfinite(discriminant).all() and (discriminant>0).all()
    delta=2*area/(low+np.sqrt(discriminant))
    assert np.min(delta)>=-1e-12 and np.max(delta-width)<=1e-12
    return np.clip(delta,0,width)


def inverse_prepared(points,state):
    target=checked_points(points);nodes=state['nodes'];m=state['marginal'];cx=state['cumulative_x']
    mass=target[:,0]*state['total'];i=np.clip(np.searchsorted(cx,mass,side='right')-1,0,len(nodes)-2)
    hx=nodes[i+1]-nodes[i];dx=invert_interval(m[i],m[i+1],hx,mass-cx[i]);x=nodes[i]+dx;alpha=dx/hx
    cy=state['cumulative_y'][i]+alpha[:,None]*(state['cumulative_y'][i+1]-state['cumulative_y'][i])
    marginal=cy[:,-1];ymass=target[:,1]*marginal
    j=np.clip((cy<=ymass[:,None]).sum(1)-1,0,len(nodes)-2);hy=nodes[j+1]-nodes[j]
    f=state['density'];low=f[i,j]+alpha*(f[i+1,j]-f[i,j]);high=f[i,j+1]+alpha*(f[i+1,j+1]-f[i,j+1])
    dy=invert_interval(low,high,hy,ymass-cy[np.arange(len(j)),j]);y=nodes[j]+dy
    return np.clip(np.c_[x,y],0.,1.)


def transport(points,field,order='xy'):
    points=checked_points(points);field=np.asarray(field,np.float64);assert order in ['xy','yx']
    state=prepare(field if order=='xy' else field.T)
    if np.ptp(field)==0:
        return points.copy(),dict(steps=0,constant_field_identity=True,order=order,
            construction='continuous_marginal_conditional_CDF',integrated_field_mass=state['total'],
            minimum_jacobian_bound=1.,maximum_jacobian_bound=1.,maximum_roundoff_clipping=0.)
    result,roundoff=forward_prepared(points if order=='xy' else points[:,::-1],state,return_clipping=True)
    if order=='yx':result=result[:,::-1].copy()
    return result,dict(steps=1,constant_field_identity=False,order=order,
        construction='continuous_marginal_conditional_CDF',integrated_field_mass=state['total'],
        minimum_jacobian_bound=float(field.min()/state['total']),maximum_jacobian_bound=float(field.max()/state['total']),
        maximum_roundoff_clipping=roundoff,work_unit='One triangular map evaluation; not comparable to an RK4 integration step.')


def inverse(points,field,order='xy'):
    points=checked_points(points);assert order in ['xy','yx'];state=prepare(field if order=='xy' else np.asarray(field).T)
    result=inverse_prepared(points if order=='xy' else points[:,::-1],state)
    return result if order=='xy' else result[:,::-1].copy()
