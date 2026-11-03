"""Dense subtree, source-tie, self-exclusion and irregular-tree oracles."""
from .common import *
from . import hierarchy_coverage_core as core
from experiments.benchmark_20261019.truth import array_sha256
from experiments.benchmark_20261019 import metrics
import numpy as np


QUAL=ROOT/'reports/hierarchy-coverage-qualification-v1.json'


def fixture(shape):
    nodes=[];owner=0
    def build(s,parent=-1):
        nonlocal owner
        index=len(nodes);nodes.append(dict(parent=parent,leaf_owner=None))
        if s is None:nodes[index]['leaf_owner']=owner;owner+=1
        else:nodes[index]['children']=[build(s[0],index),build(s[1],index)]
        return index
    build(shape);return nodes


def run():
    rng=np.random.default_rng(251027);records=[]
    for shape in [((None,None),(None,None)),(None,(None,(None,(None,None))))]:
        for shuffled in [False,True]:
            for self_match in [False,True]:
                nodes=fixture(shape);leaves=core.structure(nodes)['leaf_nodes'];n=32*len(leaves)
                if shuffled:
                    permutation=rng.permutation(len(nodes));inverse=np.argsort(permutation);old=nodes;nodes=[]
                    for i in permutation:
                        d=dict(old[i]);d['parent']=-1 if d['parent']==-1 else int(inverse[d['parent']])
                        if 'children' in d:d['children']=[int(inverse[v]) for v in d['children']]
                        nodes.append(d)
                ro=np.repeat(np.arange(len(leaves)),32);qo=rng.integers(len(leaves),size=9)
                ri=rng.permutation(np.arange(n,dtype=np.int64)+100);qi=np.arange(9,dtype=np.int64)+1000
                if self_match:qi[:2]=ri[[0,-1]]
                truth=dict(offsets=np.arange(0,145,16),ids=np.concatenate([rng.choice(ri[ri!=q],16,replace=False) for q in qi]),
                    weights=np.tile(np.r_[np.ones(10),np.full(6,5/6)],9),
                    query_ids_sha256=array_sha256(qi),reference_ids_set_sha256=array_sha256(np.sort(ri)))
                result=core.compute(nodes,ro,qo,ri,qi,truth)
                def descendants(index):
                    node=nodes[index]
                    return [node['leaf_owner']] if node['leaf_owner'] is not None else sum([descendants(j) for j in node['children']],[])
                q=rng.normal(size=(9,2));refs=rng.normal(size=(n,2))
                for row in range(9):
                    for step,node in enumerate(result['ancestor_nodes'][row]):
                        eligible=np.isin(ro,descendants(node))&(ri!=qi[row])
                        assert int(eligible.sum())==result['loaded_references'][row,step]
                        a,b=truth['offsets'][row:row+2]
                        expected=float(truth['weights'][a:b][np.isin(truth['ids'][a:b],ri[eligible])].sum()/15)
                        assert abs(expected-result['coverage'][row,step])<2e-15
                    for j,target in enumerate(core.TARGETS):
                        first=result['first_sufficient_ancestor_steps'][row,j]
                        assert result['coverage'][row,first]>=target-1e-12
                        assert first==0 or result['coverage'][row,first-1]<target-1e-12
                for step in [0,result['maximum_depth']]:
                    offsets=[0];allowed=[]
                    for row,node in enumerate(result['ancestor_nodes'][:,step]):
                        ids=ri[np.isin(ro,descendants(node))&(ri!=qi[row])];allowed.extend(ids.tolist());offsets.append(len(allowed))
                    exact=metrics.score_exact(q,refs,qi,ri,truth,budgets=[15],scaled_fractions=[],
                        eligible_offsets=np.asarray(offsets,np.int64),eligible_ids=np.asarray(allowed,np.int64))
                    np.testing.assert_allclose(exact['coverage'],result['coverage'][:,step],rtol=0,atol=2e-15)
                    np.testing.assert_array_equal(exact['eligible_reference_count'],result['loaded_references'][:,step])
                records.append(dict(leaves=len(leaves),shuffled_node_indices=shuffled,self_match=self_match,
                    dense_subtree_membership_verified=True,weighted_source_ties_verified=True,
                    first_sufficient_ancestor_and_predecessor_verified=True,exact_scorer_endpoints_replayed=True))
    immutable(QUAL,dict(status='passed',source=bind(Path(__file__)),core=bind(core.__file__),
        exact_scorer=bind(metrics.__file__),fixtures=records,no_research_map_read=True,completed_utc=now()))
    print('Hierarchy coverage qualified:',len(records),'balanced/irregular and self-exclusion fixtures.',flush=True)


if __name__=='__main__':run()
