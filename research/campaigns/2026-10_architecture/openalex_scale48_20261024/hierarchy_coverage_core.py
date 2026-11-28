"""Coverage and loading along fixed ancestor windows; no retrieval reranking."""
import numpy as np
from experiments.benchmark_20261019 import metrics


TARGETS = [.25,.5,.75,.9]


def structure(nodes):
    n=len(nodes);parent=np.full(n,-1,np.int32)
    for i,node in enumerate(nodes):
        children=node.get('children',[])
        assert (node.get('leaf_owner') is not None) == (len(children)==0)
        if children:assert len(children)==2
        for child in children:
            assert 0<=child<n and child!=i and parent[child]==-1
            parent[child]=i
    roots=np.flatnonzero(parent<0);assert len(roots)==1;root=int(roots[0])
    tin=np.full(n,-1,np.int32);tout=tin.copy();depth=tin.copy();order=[];leaves={}
    def visit(i,d):
        assert tin[i]<0;tin[i]=len(order);depth[i]=d;order.append(i)
        node=nodes[i]
        if node.get('leaf_owner') is not None:
            owner=int(node['leaf_owner']);assert owner not in leaves;leaves[owner]=i
        for child in node.get('children',[]):visit(child,d+1)
        tout[i]=len(order)
    visit(root,0);assert len(order)==n and sorted(leaves)==list(range(len(leaves)))
    for i,node in enumerate(nodes):
        if 'parent' in node:assert node['parent']==int(parent[i])
    leaf_nodes=np.asarray([leaves[i] for i in range(len(leaves))],np.int32)
    return dict(parent=parent,root=root,tin=tin,tout=tout,depth=depth,
        order=np.asarray(order,np.int32),leaf_nodes=leaf_nodes)


def compute(nodes, reference_owners, query_owners, reference_ids, query_ids, truth):
    t=structure(nodes);ro=np.asarray(reference_owners);qo=np.asarray(query_owners)
    ri=np.asarray(reference_ids,np.int64);qi=np.asarray(query_ids,np.int64)
    assert ri.shape==ro.shape and qi.shape==qo.shape and len(np.unique(ri))==len(ri)
    assert np.all((ro>=0)&(ro<len(t['leaf_nodes']))) and np.all((qo>=0)&(qo<len(t['leaf_nodes'])))
    offsets,ids,weights=metrics._validate_truth(truth,qi,ri)
    order=np.argsort(ri,kind='stable');positions=order[np.searchsorted(ri[order],ids)]
    leaf_count=np.bincount(ro,minlength=len(t['leaf_nodes']));counts=np.zeros(len(nodes),np.int64)
    counts[t['leaf_nodes']]=leaf_count
    for i in t['order'][::-1]:
        if t['parent'][i]>=0:counts[t['parent'][i]]+=counts[i]
    assert counts[t['root']]==len(ri)
    maximum=int(t['depth'].max());path=np.empty((len(qi),maximum+1),np.int32)
    path[:,0]=t['leaf_nodes'][qo]
    for step in range(1,maximum+1):
        previous=path[:,step-1];path[:,step]=np.where(previous==t['root'],t['root'],t['parent'][previous])
    assert np.all(path[:,-1]==t['root'])
    coverage=np.empty(path.shape,np.float64);loading=counts[path].copy()
    reference_tin=t['tin'][t['leaf_nodes'][ro]]
    lookup=np.searchsorted(ri[order],qi);valid=lookup<len(ri)
    self_position=np.full(len(qi),-1,np.int64)
    take=np.flatnonzero(valid);same=ri[order[lookup[take]]]==qi[take]
    self_position[take[same]]=order[lookup[take[same]]]
    for row in range(len(qi)):
        a,b=offsets[row:row+2];source_tin=reference_tin[positions[a:b]]
        node=path[row];inside=(source_tin[:,None]>=t['tin'][node])&(source_tin[:,None]<t['tout'][node])
        inside &= ids[a:b,None]!=qi[row]
        coverage[row]=(weights[a:b,None]*inside).sum(axis=0)/15
        if self_position[row]>=0:
            location=reference_tin[self_position[row]]
            loading[row]-=(location>=t['tin'][node])&(location<t['tout'][node])
    assert np.all(np.diff(loading,axis=1)>=0) and np.all(np.diff(coverage,axis=1)>=-2e-15)
    np.testing.assert_allclose(coverage[:,-1],np.ones(len(qi)),rtol=0,atol=2e-15)
    required_steps=np.empty((len(qi),len(TARGETS)),np.int32)
    required_load=np.empty_like(required_steps,dtype=np.int64)
    for column,target in enumerate(TARGETS):
        passed=coverage>=target-1e-12;assert passed[:,-1].all()
        first=np.argmax(passed,axis=1);required_steps[:,column]=first
        required_load[:,column]=loading[np.arange(len(qi)),first]
    return dict(ancestor_nodes=path,coverage=coverage,loaded_references=loading,
        first_sufficient_ancestor_steps=required_steps,first_sufficient_ancestor_load=required_load,
        root=t['root'],maximum_depth=maximum,leaf_count=len(t['leaf_nodes']))
