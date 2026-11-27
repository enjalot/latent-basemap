from .common import *
from .adaptive_pagerank_core import allocate,reference_prefix,pack_cell,recall,proposals
import itertools
import numpy as np


def run():
    pagerank_qualification = ROOT/'reports/pagerank-window-qualification-v2.json'
    pq = read(pagerank_qualification)
    assert pq['status'] == 'passed' and pq['core'] == bind(Path(__file__).with_name('pagerank_windows_core.py'))
    # Exhaust every legal choice on a deliberately non-greedy knapsack fixture.
    records=[dict(options=[dict(loss_sum=0.,loading_benefit_sum=0),dict(loss_sum=.11,loading_benefit_sum=9)]),
        dict(options=[dict(loss_sum=0.,loading_benefit_sum=0),dict(loss_sum=.13,loading_benefit_sum=11),dict(loss_sum=.21,loading_benefit_sum=16)]),
        dict(options=[dict(loss_sum=0.,loading_benefit_sum=0),dict(loss_sum=.02,loading_benefit_sum=2)])]
    knapsack=[]
    for budget in [0.,.10,.20,.25,.40]:
        got=allocate(records,1,budget,.01);best=0
        for choices in itertools.product(*[range(len(r['options'])) for r in records]):
            cost=sum(np.ceil(r['options'][j]['loss_sum']/.01-1e-10) for r,j in zip(records,choices))*.01
            if cost<=budget+1e-14:best=max(best,sum(r['options'][j]['loading_benefit_sum'] for r,j in zip(records,choices)))
        assert got['loading_reduction']==best;knapsack.append(got)
    rng=np.random.default_rng(20261024);z=rng.normal(size=(64,2));z[:3]=z[0]
    source=np.stack([rng.choice(np.delete(np.arange(64),i),15,replace=False) for i in range(64)]).astype(np.int32)
    actual=recall(z,source);expected=[]
    for i in range(64):
        delta=z-z[i];distance=delta[:,0]**2+delta[:,1]**2;distance[i]=np.inf;cut=np.partition(distance,14)[14]
        weight=np.where(distance<cut,1.,np.where(distance==cut,(15-(distance<cut).sum())/(distance==cut).sum(),0.))
        expected.append(weight[source[i]].sum()/15)
    np.testing.assert_allclose(actual,expected,rtol=0,atol=2e-15)
    lo=np.array([-2.,1.]);hi=np.array([3.,9.]);packed=pack_cell(z,lo,hi)
    work=ROOT/'data/adaptive-pagerank-fixture';work.mkdir(parents=True,exist_ok=True)
    np.save(work/'lower.npy',lo[None]);np.save(work/'upper.npy',hi[None])
    from experiments.openalex_windows_20261024.train import pack
    original,_=pack(z,dict(method='metis',lower=bind(work/'lower.npy'),upper=bind(work/'upper.npy')),np.zeros(64,np.int32))
    np.testing.assert_array_equal(packed,original)
    # Removing query endpoints leaves the exact stable reference prefix.
    rows=np.r_[np.arange(32),np.arange(100,104)];indices=np.stack([np.r_[i,np.delete(np.arange(36),i)] for i in range(36)])
    kept,ix=reference_prefix(rows,indices,32)
    np.testing.assert_array_equal(kept,np.arange(32))
    for i in range(32):np.testing.assert_array_equal(ix[i],np.r_[i,np.delete(np.arange(32),i)])
    # Reference-only disconnected source cliques exercise a real recursive split.
    neighbors=np.stack([np.r_[i,np.delete(np.arange((i//32)*32,(i//32+1)*32),i%32),np.arange((1-i//32)*32,(2-i//32)*32)] for i in range(64)]).astype(np.int32)
    nodes,options=proposals(z,neighbors,lo,hi,dict(max_depth=2,minimum=16,retention=.9,tail=.5),42)
    assert nodes[0]['split_accepted'] and nodes[0]['cut']==0
    for option in options:
        covered=np.concatenate([nodes[i]['rows'] for i in option['leaves']]);np.testing.assert_array_equal(np.sort(covered),np.arange(64))
        area=sum(float(np.prod(nodes[i]['upper']-nodes[i]['lower'])) for i in option['leaves'])
        np.testing.assert_allclose(area,np.prod(hi-lo),atol=1e-12,rtol=1e-12)
    write(ROOT/'reports/adaptive-pagerank-qualification-v1.json',dict(status='passed',core=bind(Path(__file__).with_name('adaptive_pagerank_core.py')),
        brute_force_knapsack=knapsack,fractional_map15_dense_witness=True,packing_matches_qualified_core_bitwise=True,
        reference_prefix_query_endpoints_removed=True,source_clique_split_zero_cut=True,all_tree_cuts_cover_references_and_area=True,
        pagerank_qualification=bind(pagerank_qualification),
        core_dependencies={**{f:bind(Path(__file__).with_name(f)) for f in ['pagerank_windows_core.py','adaptive_reference_core.py']}, **{f:bind(REPO/'experiments/openalex_windows_20261024'/f) for f in ['atlas_partition_v2.py','slot_swap.py','adaptive_defect_core.py','joint_adaptive_core.py','train.py']}},
        source=bind(Path(__file__)),completed_utc=now()))


if __name__=='__main__':run()
