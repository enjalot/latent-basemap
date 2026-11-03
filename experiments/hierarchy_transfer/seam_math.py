"""Parent-relative displacement repair with positive quadratic objectives."""
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import cg


def operators(graph,owner,seed):
    graph=graph.tocsr().astype(np.float64);graph=(graph+graph.T)*.5
    edges=sparse.triu(graph,k=1).tocoo();cross=owner[edges.row]!=owner[edges.col]
    count=int(cross.sum());assert 0<count<len(edges.data)
    random=np.random.default_rng(seed).choice(len(edges.data),count,replace=False)
    fullmass=float(graph.sum());crossmass=float(edges.data[cross].sum()*2)
    matrices={}
    for mode,take in [('seam',np.flatnonzero(cross)),('random',random),('all',np.arange(len(edges.data)))]:
        weight=edges.data[take].copy();weight*=crossmass/(2*weight.sum())
        w=sparse.coo_matrix((weight,(edges.row[take],edges.col[take])),shape=graph.shape).tocsr();w=w+w.T
        degree=np.asarray(w.sum(1)).ravel();laplacian=sparse.diags(degree)-w
        matrices[mode]=laplacian/(fullmass/graph.shape[0])
    metadata={'source_edges_undirected':len(edges.data),'cross_edges_undirected':count,
        'cut_affinity_fraction':crossmass/fullmass,'cross_degree_node_fraction':float(np.mean(matrices['seam'].diagonal()>0)),
        'random_edge_count':len(random),'random_fraction_actually_crossing':float(cross[random].mean()),
        'all_modes_total_attractive_weight':crossmass,'normalization_degree':fullmass/graph.shape[0],
        'objective':'min||r_new-r_stitched||^2+lambda*r_new.T*(L/mean_full_degree)*r_new; y=parent+r_new',
        'target_edge_difference':'parent displacement across selected edges; does not force coincident neighboring points',
        'random_seed':seed}
    return matrices,metadata


def repair(parent,stitched,laplacian,strength):
    residual=np.asarray(stitched,np.float64)-np.asarray(parent,np.float64)
    system=sparse.eye(len(parent),format='csr')+strength*laplacian
    result=np.empty_like(residual);iterations=[];relative=[]
    for d in range(residual.shape[1]):
        calls=[0]
        def count(_):calls[0]+=1
        result[:,d],info=cg(system,residual[:,d],x0=residual[:,d],rtol=1e-8,atol=1e-12,maxiter=200,callback=count)
        assert info==0,('cg_convergence',info)
        rel=np.linalg.norm(system@result[:,d]-residual[:,d])/max(np.linalg.norm(residual[:,d]),1e-20)
        assert rel<=2e-8 or np.linalg.norm(residual[:,d])==0
        iterations.append(calls[0]);relative.append(float(rel))
    original_objective=float(strength*np.sum(residual*(laplacian@residual)))
    objective=float(np.sum((result-residual)**2)+strength*np.sum(result*(laplacian@result)))
    assert objective<=original_objective+1e-8*max(1,original_objective)
    return np.asarray(parent,np.float64)+result,{'strength':strength,'iterations':iterations,
        'relative_equation_residual':relative,'objective_before':original_objective,'objective_after':objective}


def fixture():
    rng=np.random.default_rng(202610181430);n=64
    raw=sparse.random(n,n,density=.2,random_state=42,format='csr');graph=raw+raw.T;owner=np.arange(n)%4
    matrices,metadata=operators(graph,owner,42);parent=rng.normal(size=(n,3));local=parent+rng.normal(size=(n,3))
    error=0
    for name,matrix in matrices.items():
        for strength in [.25,1.,4.]:
            proposed,record=repair(parent,local,matrix,strength)
            oracle=parent+np.linalg.solve(np.eye(n)+strength*matrix.toarray(),local-parent)
            error=max(error,float(np.max(np.abs(oracle-proposed))))
            np.testing.assert_allclose(proposed,oracle,atol=1e-7,rtol=1e-7)
            same,_=repair(parent,parent,matrix,strength);np.testing.assert_array_equal(same,parent)
    return {'dense_linear_oracle_cases':9,'maximum_coordinate_difference':error,'zero_residual_fixed_exactly':True}
