"""Independent finite-graph, identity, boundary and hierarchy fixtures."""
from .common import *
from . import mst_windows_core as core
from .adaptive_reference_core import proposals as original_proposals
import numpy as np
from scipy.spatial.distance import cdist


def neighbors(x, ids):
    gap = np.maximum(0., cdist(x,x,'sqeuclidean')/2)
    result = []
    for i,row in enumerate(gap):
        order = np.lexsort((ids,row)); order = order[order != i]
        result.append(np.r_[i,order])
    result = np.asarray(result,np.int32)
    return result,np.take_along_axis(gap,result,axis=1)


def oracle(neighbors, gaps, ids, mode):
    n = len(ids); weights = {}; core_distance = np.sqrt(2*np.maximum(gaps[:,1:16],0)).max(axis=1)
    for i in range(n):
        for j,gap in zip(neighbors[i,1:16],gaps[i,1:16]):
            value = float(np.sqrt(2*max(0.,gap)))
            if mode == 'mutual_reachability': value=max(value,float(core_distance[i]),float(core_distance[j]))
            pair=tuple(sorted((i,int(j))));weights[pair]=max(value,weights.get(pair,0.))
    order = sorted(weights,key=lambda p:(weights[p],min(int(ids[p[0]]),int(ids[p[1]])),max(int(ids[p[0]]),int(ids[p[1]]))))
    group=list(range(n));selected=[]
    for i,j in order:
        if group[i] == group[j]: continue
        old,new=group[j],group[i];group=[new if g==old else g for g in group];selected.append((i,j))
    return selected,weights,len(set(group))


def stable_edges(edges,ids):
    return sorted(tuple(sorted((int(ids[a]),int(ids[b])))) for a,b in edges)


def run():
    rng=np.random.default_rng(9024);checks=[]
    for kind in ['complete','disconnected','zero','unequal_density']:
        if kind == 'complete': x=rng.normal(size=(16,6))
        elif kind == 'zero': x=np.zeros((20,6))
        else:
            x=np.r_[rng.normal(0,.03,size=(32,6)),rng.normal(2,.03 if kind=='disconnected' else .3,size=(32,6))]
        ids=rng.permutation(np.arange(len(x))*13+900);ind,gap=neighbors(x,ids)
        for mode in ['euclidean','mutual_reachability']:
            out=core.forest(ind,gap,ids,mode);expected,weights,components=oracle(ind,gap,ids,mode)
            assert stable_edges(out['edges'],ids)==stable_edges(expected,ids)
            np.testing.assert_allclose(out['original_edge_weight_sum'],sum(weights[p] for p in expected),rtol=1e-14,atol=1e-14)
            assert out['components']==components
            perm=rng.permutation(len(x));pi,pg=neighbors(x[perm],ids[perm]);other=core.forest(pi,pg,ids[perm],mode)
            assert stable_edges(out['edges'],ids)==stable_edges(other['edges'],ids[perm])
            if kind=='zero': assert out['components']==1 and len(out['edges'])==len(x)-1 and out['original_edge_weight_sum']==0
            if len(x)>=64:
                rule=dict(minimum=16,retention=.9,tail=.5,tree_cut_candidates=16,max_depth=2)
                candidates,_=core.candidates(ind,gap,ids,rule,mode)
                graph=np.zeros((len(x),len(x)),np.int32)
                for i in range(len(x)):
                    for j in ind[i,1:16]:graph[i,j]=graph[j,i]=1
                for c in candidates:
                    l=c['labels'];cut=sum(graph[i,j] for i in range(len(x)) for j in range(len(x)) if l[i]==0 and l[j]==1)
                    volume=min(graph[l==0].sum(),graph[l==1].sum())
                    assert c['cut']==cut and c['conductance']==cut/volume
                labels,receipt=core.choose_split(ind,gap,ids,rule,mode)
                pl,pr=core.choose_split(pi,pg,ids[perm],rule,mode)
                assert (labels is None)==(pl is None)
                if labels is not None:
                    inverse=np.argsort(perm);np.testing.assert_array_equal(labels[:,None]==labels[None,:],pl[inverse,None]==pl[inverse][None,:])
                    assert receipt['selected']['coverage'][0]['mean']>=.9 and receipt['selected']['coverage'][1]['mean']>=.9
                world=rng.uniform(.1,.9,size=(len(x),2));nodes,options=core.proposals(world,ind,gap,ids,np.zeros(2),np.ones(2),rule,mode)
                old,_=original_proposals(world,ind,np.zeros(2),np.ones(2),dict(rule,max_depth=0),42)
                for key in ['coordinates','source_recall','rows']:np.testing.assert_array_equal(nodes[0][key],old[0][key])
                for node in nodes:
                    assert ((node['coordinates']>=node['lower']) & (node['coordinates']<node['upper'])).all()
                for option in options:
                    allrows=np.concatenate([nodes[i]['rows'] for i in option['leaves']]);np.testing.assert_array_equal(np.sort(allrows),np.arange(len(x)))
                    expected_loss=max(0.,nodes[0]['score_sum']-sum(nodes[i]['score_sum'] for i in option['leaves']))
                    assert option['loss_sum']==expected_loss
                # Filter two public-query positions out of a complete cached prefix.
                rows=rng.permutation(np.arange(len(x)));rr,ni,nd=core.prefix_distances(rows,ind,gap,len(x)-2)
                selected=np.flatnonzero(rows<len(x)-2)
                for local,oldrow in enumerate(selected):
                    allowed=[j for j in ind[oldrow] if rows[j]<len(x)-2]
                    np.testing.assert_array_equal(rr[ni[local]],rows[allowed[:ni.shape[1]]])
                    lookup={int(j):float(d) for j,d in zip(ind[oldrow],gap[oldrow])}
                    np.testing.assert_array_equal(nd[local],[lookup[int(j)] for j in allowed[:ni.shape[1]]])
            checks.append(dict(fixture=kind,mode=mode,vertices=len(x),edges=len(out['edges']),components=components))
    dependencies=[core.__file__,Path(core.__file__).with_name('adaptive_reference_core.py'),Path(core.__file__).with_name('pagerank_windows_core.py'),
        REPO/'experiments/openalex_windows_20261024/joint_adaptive_core.py',REPO/'experiments/openalex_windows_20261024/slot_swap.py',
        REPO/'experiments/openalex_windows_20261024/adaptive_defect_core.py']
    out=ROOT/'reports/mst-windows-qualification-v1.json'
    immutable(out,dict(status='passed',fixtures=checks,independent_kruskal_edge_and_weight_oracle=True,
        zero_weight_edges_retained=True,stable_identity_permutation_invariant=True,conductance_exhaustive_replay=True,
        original_root_coordinates_and_source_proxy_exact=True,leaf_cover_and_half_open_bounds=True,
        paired_reference_prefix_distance_replay=True,core_dependencies=[bind(p) for p in dependencies],
        source=bind(Path(__file__)),completed_utc=now()))
    print(json.dumps(dict(status='passed',fixtures=len(checks),output=str(out))))


if __name__=='__main__':run()
