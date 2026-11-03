"""Source-only level-set cuts of fixed multiscale graph-filtered probes.

H=(I+D^-1/2 A D^-1/2)/2; H^t is a lazy diffusion polynomial,
not an exact continuous heat kernel or the spectral graph-wavelet transform.
"""
import types
import numpy as np
from . import pagerank_windows_core as walk
from . import adaptive_pagerank_core as hierarchy


def filtered(a, probes, times):
    assert a.shape[0]==a.shape[1] and (a-a.T).nnz==0
    degree=np.asarray(a.sum(axis=1)).ravel();assert (degree>0).all()
    assert np.isfinite(a.data).all() and (a.data>=0).all()
    probes=np.asarray(probes,np.float64);assert probes.ndim==2 and len(probes)==len(degree)
    times=sorted(set(int(t) for t in times));assert times and times[0]>0
    root=np.sqrt(degree);stationary=root/np.linalg.norm(root)
    value=probes-stationary[:,None]*(stationary@probes)[None,:]
    initial_norm=np.linalg.norm(value,axis=0);outputs={}
    inv=1/root
    for step in range(1,times[-1]+1):
        value=.5*(value+inv[:,None]*(a@(value*inv[:,None])))
        if step in times:
            assert np.isfinite(value).all()
            assert np.all(np.linalg.norm(value,axis=0)<=initial_norm+1e-12)
            outputs[step]=value.copy()
    return outputs,dict(times=times,probes=probes.shape[1],stationary_projection=True,
        stationary_inner_product_max=float(np.max(abs(stationary@value))),
        initial_column_norms=initial_norm.tolist(),final_column_norms=np.linalg.norm(value,axis=0).tolist())


def choose_split(neighbors,rule,seed):
    n=len(neighbors);assert n>=2*rule['minimum'];a=walk.source_adjacency(neighbors)
    degree=np.asarray(a.sum(axis=1)).ravel();rng=np.random.default_rng(seed)
    probes=(2*rng.integers(0,2,size=(n,rule.get('diffusion_probes',4)))-1).astype(np.float64)
    signals,receipt=filtered(a,probes,rule.get('diffusion_times',[4,32]))
    candidates=[];gap=max(1,int(np.ceil(.02*n)))
    for step,vectors in signals.items():
        for column in range(vectors.shape[1]):
            # Existing sweep divides by degree. This input orders the random-
            # walk signal D^-1/2 H^t probe, with stable local source-ID ties.
            value=vectors[:,column]*np.sqrt(degree)
            s=walk.sweep(a,value);k=s['population']
            allowed=np.flatnonzero((k>=rule['minimum'])&(n-k>=rule['minimum']))
            ordered=allowed[np.lexsort((k[allowed],-(k[allowed]*(n-k[allowed])),s['conductance'][allowed]))]
            selected=[]
            for index in ordered:
                count=int(k[index])
                if any(abs(count-other)<gap for other in selected):continue
                selected.append(count)
                candidates.append(dict(conductance=float(s['conductance'][index]),cut=float(s['cut'][index]),
                    benefit=count*(n-count),count=count,time=step,probe=column,seed=int(seed),order=s['order']))
                if len(selected)==rule.get('prefixes_per_sweep',16):break
    candidates.sort(key=lambda c:(c['conductance'],-c['benefit'],c['time'],c['probe'],c['count']))
    tried=[]
    for c in candidates:
        labels=np.ones(n,np.int32);labels[c['order'][:c['count']]]=0
        accepted,detail=walk.diagnostics(neighbors,labels,minimum=rule['minimum'],retention=rule['retention'],tail=rule['tail'])
        entry={k:v for k,v in c.items() if k!='order'};entry.update(accepted=accepted,coverage=detail);tried.append(entry)
        if accepted:
            return labels,dict(accepted=True,selected=entry,attempted=tried,candidate_count=len(candidates),
                diffusion=receipt,source_graph='Unweighted symmetric reference-only source15 union.',
                method='Fixed signed probes,normalized lazy-diffusion polynomials,degree-corrected level-set sweeps.')
    return None,dict(accepted=False,attempted=tried,candidate_count=len(candidates),diffusion=receipt,
        rejection='No fixed filtered-probe sweep passes unchanged source-retention,tail,size andexact-prefix gates.')


def proposals(world,indices,lo,hi,rule,seed):
    visits=[0]
    def choose(neighbors,rule):
        local_seed=seed+visits[0];visits[0]+=1
        return choose_split(neighbors,rule,local_seed)
    namespace=dict(hierarchy.proposals.__globals__,choose_split=choose)
    function=types.FunctionType(hierarchy.proposals.__code__,namespace)
    assert function.__code__ is hierarchy.proposals.__code__
    return function(world,indices,lo,hi,rule,seed)


def qualify():
    from .common import ROOT,Path,bind,read,immutable,now
    from scipy.sparse import csr_matrix
    rng=np.random.default_rng(17261025);records=[]
    for n in [8,17,33]:
        a=np.triu(rng.random((n,n))<.3,1);a=a|a.T
        # Connected ring guarantees positive degree without hiding isolated
        # components in the separate recursive fixture.
        for i in range(n):a[i,(i+1)%n]=a[(i+1)%n,i]=True
        a=a.astype(np.float64);probes=rng.normal(size=(n,4));times=[1,4,32]
        actual,detail=filtered(csr_matrix(a),probes,times)
        degree=a.sum(1);root=np.sqrt(degree);s=root/np.linalg.norm(root)
        h=.5*(np.eye(n)+a/root[:,None]/root[None,:]);z=probes-s[:,None]*(s@probes)[None,:]
        for t in times:np.testing.assert_allclose(actual[t],np.linalg.matrix_power(h,t)@z,atol=2e-14,rtol=2e-13)
        permutation=rng.permutation(n);other,_=filtered(csr_matrix(a[permutation][:,permutation]),probes[permutation],times)
        for t in times:np.testing.assert_allclose(other[t],actual[t][permutation],atol=2e-14,rtol=2e-13)
        assert detail['stationary_inner_product_max']<1e-12
        records.append(dict(vertices=n,dense_polynomial_replay=True,permuted_operator_and_probes_equivariant=True))
    n=256;group=np.arange(n)//64
    neighbors=np.stack([np.r_[i,np.flatnonzero((group==group[i])&(np.arange(n)!=i)),np.flatnonzero(group!=group[i])][:96] for i in range(n)]).astype(np.int32)
    rule=dict(max_depth=2,minimum=32,retention=.9,tail=.5,diffusion_times=[4,32],diffusion_probes=4,prefixes_per_sweep=16)
    labels,detail=choose_split(neighbors,rule,42);replay,second=choose_split(neighbors,rule,42)
    assert labels is not None;np.testing.assert_array_equal(labels,replay);assert detail==second
    a=walk.source_adjacency(neighbors);sides=[np.flatnonzero(labels==i) for i in [0,1]]
    assert float(a[sides[0]][:,sides[1]].sum())==detail['selected']['cut']
    world=rng.uniform(.01,.99,size=(n,2));lo=np.zeros(2);hi=np.ones(2)
    nodes,options=proposals(world,neighbors,lo,hi,rule,42)
    # Check every selected cut, including unsplit and asymmetric child cases.
    for option in options:
        selected=[nodes[j] for j in option['leaves']]
        np.testing.assert_array_equal(np.sort(np.concatenate([v['rows'] for v in selected])),np.arange(n))
        area=0.
        for node in selected:
            assert ((node['coordinates']>=node['lower'])&(node['coordinates']<node['upper'])).all()
            area+=float(np.prod(node['upper']-node['lower']))
        np.testing.assert_allclose(area,1.,atol=1e-14,rtol=0)
    np.testing.assert_array_equal(nodes[0]['coordinates'],world)
    np.testing.assert_array_equal(nodes[0]['source_recall'],hierarchy.recall(world,neighbors[:,1:16]))
    deps=[Path(__file__),Path(walk.__file__),Path(hierarchy.__file__),Path(hierarchy.__file__).with_name('adaptive_reference_core.py')]
    immutable(ROOT/'reports/diffusion-windows-qualification-v1.json',dict(status='passed',core=bind(Path(__file__)),
        operator_fixtures=records,deterministic_cut_replay=True,exhaustive_selected_edge_cut=True,
        recursion=dict(nodes=len(nodes),options=len(options),root_geometry_and_proxy_bitwise=True,all_cuts_cover_rows_and_area=True),
        core_dependencies=[bind(p) for p in deps],inherited_hierarchy_code_object_unchanged=True,
        qualification_only_no_real_data_read=True,completed_utc=now()))
    print('Diffusion operator,stable sweeps andrecursive windows qualified on synthetic data.',flush=True)


if __name__=='__main__':qualify()
