"""Triangle-enriched PageRank cuts; a source-only MAPPR-inspired adaptation.

Each original source15-union edge retains weight one and gains its triangle
count. This regularized mixture uses the existing deterministic power solver,
not MAPPR's approximate local-push algorithm or its runtime guarantees.
"""
import types
import itertools
import numpy as np
from scipy.sparse import csr_matrix
from . import pagerank_windows_core as walk
from . import adaptive_pagerank_core as hierarchy


def injected(function, **dependencies):
    namespace = dict(function.__globals__); namespace.update(dependencies)
    result = types.FunctionType(function.__code__, namespace, function.__name__,
                                function.__defaults__, function.__closure__)
    result.__kwdefaults__ = function.__kwdefaults__
    return result


def enriched(a):
    assert a.shape[0] == a.shape[1] and (a-a.T).nnz == 0
    assert not a.diagonal().any() and (a.data == 1).all()
    triangles = a.multiply(a@a).tocsr(); triangles.eliminate_zeros(); triangles.sort_indices()
    assert (triangles-triangles.T).nnz == 0 and np.array_equal(triangles.data, np.floor(triangles.data))
    result = (a+triangles).tocsr(); result.sort_indices()
    assert result.nnz == a.nnz and (result.data >= 1).all()
    assert np.array_equal(result.indices, a.indices) and np.array_equal(result.indptr, a.indptr)
    count = float(triangles.sum())/6; assert count == int(count)
    return result, dict(triangles=int(count), undirected_edges=a.nnz//2,
        edges_in_triangles=triangles.nnz//2, weighted_directed_mass=float(result.sum()),
        weight_quantiles=np.quantile(result.data,[0,.1,.5,.9,1]).tolist(),
        edge_formula='W = A + A elementwise (A @ A); A is the binary symmetric source15 union.')


def source_adjacency(neighbors):
    return enriched(walk.source_adjacency(neighbors))[0]


def choose_split(neighbors, rule):
    function = injected(walk.choose_split, source_adjacency=source_adjacency)
    labels, detail = function(neighbors, rule)
    _, graph = enriched(walk.source_adjacency(neighbors))
    detail['source_graph'] = 'Triangle-enriched symmetric source15 union: edge weight one plus common-neighbor triangle count.'
    detail['motif_graph'] = graph
    detail['algorithm_scope'] = 'Same PageRank seeds, restart values, sweep proposals and original source-retention gates. Weighted conductance is for the edge-plus-triangle mixture, not pure motif conductance.'
    return labels, detail


def proposals(world, indices, lo, hi, rule, seed):
    return injected(hierarchy.proposals, choose_split=choose_split)(world,indices,lo,hi,rule,seed)


def qualify():
    from .common import ROOT,Path,bind,read,immutable,now
    rng = np.random.default_rng(1025); witnesses = []
    for n, probability in [(9,.3),(13,.7),(23,.2)]:
        a = np.triu(rng.random((n,n)) < probability,1); a = (a|a.T).astype(np.float64)
        expected = a.copy(); triangles = 0
        for i,j,k in itertools.combinations(range(n),3):
            if a[i,j] and a[i,k] and a[j,k]:
                triangles += 1
                for u,v in [(i,j),(i,k),(j,k)]: expected[u,v] += 1; expected[v,u] += 1
        actual, detail = enriched(csr_matrix(a)); np.testing.assert_array_equal(actual.toarray(), expected)
        assert detail['triangles'] == triangles
        permutation = rng.permutation(n); permuted,_ = enriched(csr_matrix(a[permutation][:,permutation]))
        np.testing.assert_array_equal(permuted.toarray(), expected[permutation][:,permutation])
        witnesses.append(dict(vertices=n,triangles=triangles,exhaustive_triangle_enumeration=True,permutation_equivariant=True))
    # Complete bipartite source neighborhoods contain no triangles, so the
    # numerical cut/recursion core must replay the unweighted path exactly.
    n = 32
    neighbors = np.stack([np.r_[i,np.arange(16,32) if i<16 else np.arange(16),np.delete(np.arange(16) if i<16 else np.arange(16,32),i%16)] for i in range(n)]).astype(np.int32)
    plain = walk.source_adjacency(neighbors); weighted,detail = enriched(plain)
    assert detail['triangles'] == 0; np.testing.assert_array_equal(plain.toarray(),weighted.toarray())
    rule = dict(max_depth=2,minimum=16,retention=.9,tail=.5,pagerank_seeds=4,pagerank_alphas=[.15,.03],prefixes_per_sweep=16)
    a,ad = walk.choose_split(neighbors,rule); b,bd = choose_split(neighbors,rule)
    assert a is None and b is None
    for key in ['attempted','candidate_count','seeds','solvers']: assert ad[key] == bd[key]
    # Independently solve the weighted lazy-walk linear system.
    n = 32
    neighbors = np.stack([np.r_[i,rng.permutation(np.delete(np.arange(n),i))] for i in range(n)]).astype(np.int32)
    weighted,_ = enriched(walk.source_adjacency(neighbors)); dense = weighted.toarray(); degree = dense.sum(1)
    solvers = []
    for alpha in [.03,.15,1.]:
        seeds = [0,7]; actual,detail = walk.pagerank(weighted,seeds,alpha)
        rhs = np.zeros((n,2)); rhs[seeds,np.arange(2)] = alpha
        oracle = np.linalg.solve(np.eye(n)-(1-alpha)*.5*(np.eye(n)+dense.T/degree[None,:]),rhs)
        error = np.abs(actual-oracle).sum(0)
        assert error.max() <= 1e-7
        for j in range(2):
            s = walk.sweep(weighted,actual[:,j])
            for index,count in enumerate(s['population']):
                left,right = s['order'][:count],s['order'][count:]
                cut = dense[left][:,right].sum()
                assert cut == s['cut'][index]
                assert cut/min(degree[left].sum(),degree[right].sum()) == s['conductance'][index]
        solvers.append(dict(alpha=alpha,linear_solve_l1_error=error.tolist(),all_weighted_sweep_cuts_replayed=True))
    # Eight disjoint source cliques produce a real two-level hierarchy.
    n = 128; allrows = np.arange(n)
    neighbors = np.stack([np.r_[i,np.delete(np.arange((i//16)*16,(i//16+1)*16),i%16),allrows[allrows//16!=i//16]] for i in allrows]).astype(np.int32)
    world = rng.uniform([.1,.1],[.9,.9],size=(n,2)); lo=np.zeros(2);hi=np.ones(2)
    nodes,options = proposals(world,neighbors,lo,hi,rule,42)
    assert len(nodes) == 7 and max(x['depth'] for x in nodes) == 2
    np.testing.assert_array_equal(nodes[0]['coordinates'],world)
    np.testing.assert_array_equal(nodes[0]['source_recall'],hierarchy.recall(world,neighbors[:,1:16]))
    for option in options:
        leaves = [nodes[k] for k in option['leaves']]
        np.testing.assert_array_equal(np.sort(np.concatenate([node['rows'] for node in leaves])),allrows)
        np.testing.assert_allclose(sum(np.prod(node['upper']-node['lower']) for node in leaves),1.,rtol=0,atol=1e-14)
        for node in leaves:
            assert ((node['coordinates']>=node['lower']) & (node['coordinates']<node['upper'])).all()
    inherited = ROOT/'reports/adaptive-pagerank-qualification-v1.json'
    assert read(inherited)['status'] == 'passed'
    deps = [Path(__file__),Path(walk.__file__),Path(hierarchy.__file__),Path(hierarchy.__file__).with_name('adaptive_reference_core.py')]
    immutable(ROOT/'reports/motif-windows-qualification-v1.json',dict(status='passed',
        triangle_enumeration=witnesses,zero_triangle_cut_path_replays=True,weighted_pagerank_and_sweeps=solvers,
        recursion=dict(nodes=len(nodes),max_depth=2,root_coordinates_and_proxy_exact=True,
            every_basis_covers_all_rows_and_area=True,half_open_containment=True),
        original_cut_and_hierarchy_code_objects_unchanged=True,core_dependencies=[bind(p) for p in deps],
        inherited_qualification=bind(inherited),qualification_only_no_real_data_read=True,completed_utc=now()))
    print('Triangle-enriched PageRank core qualified on synthetic graphs')


if __name__ == '__main__': qualify()
