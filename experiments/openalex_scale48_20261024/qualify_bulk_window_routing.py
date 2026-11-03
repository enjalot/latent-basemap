"""Exhaustive small routing/cover oracles and exact masked-scoring replays."""
from .common import *
from . import bulk_window_core as core
from . import query_adaptive_zoom_core as scorer
from experiments.benchmark_20261019.truth import array_sha256
import itertools
import numpy as np

QUAL=ROOT/'reports/bulk-window-routing-qualification-v1.json'


def fixture(leaves=8):
    nodes=[]
    def visit(first,last,parent=-1,depth=0):
        node=len(nodes);nodes.append(dict(parent=parent,depth=depth,children=[],leaf_owner=None))
        if last-first==1:nodes[node]['leaf_owner']=first
        else:
            mid=(first+last)//2
            nodes[node]['children']=[visit(first,mid,node,depth+1),visit(mid,last,node,depth+1)]
        return node
    visit(0,leaves);return nodes


def covers(tree,marked,node=None):
    if node is None:node=tree['root']
    times=tree['tin'][tree['leaf_nodes'][marked]]
    if not np.any((times>=tree['tin'][node])&(times<tree['tout'][node])):return [()]
    children=tree['nodes'][node]['children']
    if not children:return [(node,)]
    return [(node,)]+[a+b for a in covers(tree,marked,children[0]) for b in covers(tree,marked,children[1])]


def normalized(value):
    if isinstance(value,dict):return {k:normalized(v) for k,v in value.items()}
    if isinstance(value,np.ndarray):return value.tolist()
    return value


def run():
    intent=ROOT/'registrations/round31-bulk-window-routing-intent-v1.json'
    assert read(intent)['status']=='intent_before_qualification_and_new_routing_outcomes'
    rng=np.random.default_rng(31025);nodes=fixture();pop=rng.integers(20,65,8);tree=core.tree_state(nodes,pop)
    marking=0
    for _ in range(32):
        anchors=rng.integers(0,8,15);counts=np.bincount(anchors,minlength=8);owner=int(np.argmax(counts))
        for target in [8,12,14,15]:
            selected,mass=core.mark(anchors,owner,pop,target)
            feasible=[(len(s),s) for k in range(1,9) for s in itertools.combinations(range(8),k)
                if owner in s and sum(counts[list(s)])>=target]
            assert len(selected)==min(k for k,_ in feasible) and mass>=target
            replay=core.mark(anchors.copy(),owner,pop.copy(),target)
            np.testing.assert_array_equal(selected,replay[0]);assert mass==replay[1];marking+=1
    # Equal indicator mass uses population, first anchor occurrence, then owner.
    anchors=np.array([0,1,2,3,4,5,6,7,0,1,2,3,4,5,6]);equal=np.full(8,100)
    expected=[0,1,2,3,4,5];np.testing.assert_array_equal(core.mark(anchors,0,equal,12)[0],expected)
    unequal=equal.copy();unequal[6]=1
    np.testing.assert_array_equal(core.mark(anchors,0,unequal,8)[0],[0,6,1,2])
    crowded=np.arange(15);limited,mass=core.mark(crowded,0,np.ones(16,dtype=int),14)
    assert len(limited)==8 and mass==8<14
    cover_cases=dp_cases=0
    for bitmask in range(1,256):
        marked=np.flatnonzero([(bitmask>>i)&1 for i in range(8)])
        cover=core.exact_cover(tree,marked)
        np.testing.assert_array_equal(core.covered_leaves(tree,cover),marked)
        assert sum(tree['counts'][cover])==sum(pop[marked]);cover_cases+=1
        if bitmask%7:continue
        for price in [1.,float(pop.sum()/8),1000.]:
            actual,record=core.coalesced_cover(tree,marked,price)
            possible=covers(tree,marked)
            optimum=min(float(tree['counts'][list(c)].sum())+price*len(c) for c in possible)
            assert record['unconstrained_cost']==optimum
            loaded=core.covered_leaves(tree,actual);assert np.isin(marked,loaded).all()
            assert sum(pop[loaded])<=2*sum(pop[marked])
            if record['overfetch_fallback']:np.testing.assert_array_equal(actual,cover)
            else:assert float(sum(pop[loaded]))+price*len(actual)==optimum
            dp_cases+=1
    rare=core.tree_state(nodes,np.array([1,100,1,100,100,100,100,100]))
    actual,record=core.coalesced_cover(rare,np.array([0,2]),1000.)
    assert record['overfetch_fallback'];np.testing.assert_array_equal(core.covered_leaves(rare,actual),[0,2])
    lo=np.c_[np.arange(8),np.zeros(8)];hi=lo+1
    requests=[]
    for owner in [0,3,7]:
        anchors=np.r_[np.repeat(owner,5),rng.integers(0,8,10)];query=np.array([owner+.5,.5])
        result=core.route(tree,anchors,owner,query,lo,hi,pop.sum()/512)
        requests.append((anchors,owner,query,result))
        assert result['geometric_count12']['marked_leaves'][0]==owner
        assert len(result['geometric_count12']['marked_leaves'])==len(result['bulk12']['marked_leaves'])
        for arm in core.ARMS:
            r=result[arm];assert owner in r['loaded_leaves'] and r['loaded_references']>=pop[owner]
    for anchors,owner,query,result in requests[::-1]:
        assert normalized(core.route(tree,anchors,owner,query,lo,hi,pop.sum()/512))==normalized(result)
    q=np.array([3.5,.5]);np.testing.assert_array_equal(core.geometric(q,3,lo,hi,np.ones(8,int),3),[3,2,4])
    # Preserve scorer behavior for noncontiguous unions, source/map cutoff ties,
    # global-N fractional budgets and actual self exclusion.
    score_cases=[]
    for collapsed,self_match in [(False,False),(True,False),(False,True)]:
        n=16000;refs=rng.normal(size=(n,2));refs[3:9]=refs[2]
        if collapsed:refs[:]=0
        query=rng.normal(size=2);ri=rng.permutation(n).astype(np.int64)+100
        qi=int(ri[3]) if self_match else 999999
        positions=np.r_[np.arange(2000),np.arange(6000,8000)]
        truth_positions=np.r_[np.arange(4,14),np.arange(12000,12006)]
        weights=np.r_[np.ones(10),np.full(6,5/6)]
        truth=dict(offsets=np.array([0,16],np.int64),ids=ri[truth_positions],weights=weights,
            query_ids_sha256=array_sha256(np.array([qi],np.int64)),reference_ids_set_sha256=array_sha256(np.sort(ri)))
        actual=scorer.score_view(query,refs[positions],positions,ri,truth_positions,weights,qi)
        expected=scorer.metrics.score_exact(query[None],refs,np.array([qi],np.int64),ri,truth,
            eligible_offsets=np.array([0,len(positions)],np.int64),eligible_ids=ri[positions],
            budgets=scorer.metrics.PRIMARY_BUDGETS,scaled_fractions=scorer.metrics.SCALED_FRACTIONS)
        for key,value in actual.items():
            target=expected[key] if key in ['rank_strictly_closer','rank_tie_count'] else expected[key][0]
            np.testing.assert_array_equal(value,target)
        permutation=rng.permutation(len(positions));replay=scorer.score_view(query,refs[positions[permutation]],
            positions[permutation],ri,truth_positions,weights,qi)
        for key in actual:np.testing.assert_array_equal(actual[key],replay[key])
        assert actual['coverage']==2/3 and actual['requested_budget'][-1]==160
        score_cases.append(dict(collapsed=collapsed,self_match=self_match,noncontiguous_leaf_union=True,
            exact_all_returned_fields=True,full_population_fractional_budgets=True))
    immutable(QUAL,dict(status='passed',source=bind(Path(__file__)),core=bind(core.__file__),intent=bind(intent),
        bound_sources=[bind(core.structure.__globals__['__file__']),bind(scorer.__file__),bind(scorer.metrics.__file__)],
        exhaustive_marking_minimum_cardinality_fixtures=marking,exact_union_cover_fixtures=cover_cases,
        exhaustive_tree_cover_cost_fixtures=dp_cases,explicit_overfetch_fallback=True,
        marking_ties_cap_failure_geometry_ties_and_request_order=True,
        dense_masked_score_oracles=score_cases,no_production_source_or_query_outcome_read=True,completed_utc=now()))
    print('Bulk-window core qualified:',marking,'marking,',cover_cases,'union,',dp_cases,'DP and three dense scorer fixtures.',flush=True)


if __name__=='__main__':run()
