"""Bounded binary partition recombination inspired by KaFFPaE section4.1.

The at-most-four label-intersection atoms can contain disconnected vertices.
They are coarser than the paper's connected overlay clustering. This is exact
enumeration on those atoms, not KaFFPaE, multilevel refinement or evolution.
"""
import itertools
import inspect
import numpy as np
from scipy.sparse import csr_matrix
from . import adaptive_reference_core as original
from . import adaptive_pagerank_core as hierarchy
from . import pagerank_windows_core as walk
from .adaptive_reference_core import reference_prefix, restrict_prefix, pack_cell, recall, allocate
from experiments.openalex_windows_20261024.joint_adaptive_core import diagnostics


def candidates(a,first,second):
    n=a.shape[0]
    assert a.shape==(n,n) and (a-a.T).nnz==0 and a.diagonal().sum()==0
    assert np.isfinite(a.data).all() and (a.data>=0).all() and np.equal(a.data,np.floor(a.data)).all()
    first,second=np.asarray(first,np.int32),np.asarray(second,np.int32)
    assert first.shape==second.shape==(n,)
    assert set(first)==set(second)=={0,1}
    pairs,atoms=np.unique(np.column_stack((first,second)),axis=0,return_inverse=True)
    k=len(pairs);assert 2<=k<=4
    counts=np.bincount(atoms,minlength=k)
    row=np.repeat(np.arange(n),np.diff(a.indptr))
    coarse=np.zeros((k,k),np.int64)
    np.add.at(coarse,(atoms[row],atoms[a.indices]),a.data.astype(np.int64))
    assert np.array_equal(coarse,coarse.T) and coarse.sum()==a.data.sum()
    volume=coarse.sum(axis=1)
    degree=np.asarray(a.sum(axis=1)).ravel()
    np.testing.assert_array_equal(volume,np.bincount(atoms,weights=degree,minlength=k))
    output=[]
    for mask in range(1,1<<(k-1)):
        assignment=np.array([0]+[(mask>>i)&1 for i in range(k-1)],np.int32)
        labels=assignment[atoms]
        cut=int(coarse[np.ix_(assignment==0,assignment==1)].sum())
        left=int(counts[assignment==0].sum());right=n-left
        denominator=int(min(volume[assignment==0].sum(),volume[assignment==1].sum()))
        assert left>0 and right>0 and denominator>0
        parent=any(np.array_equal(labels,p) or np.array_equal(labels,1-p) for p in [first,second])
        output.append(dict(labels=labels,cut=cut,conductance=cut/denominator,
            count=left,benefit=left*right,mask=mask,inherited_parent=parent))
    assert len(output)==2**(k-1)-1<=7
    for parent in [first,second]:
        assert any(np.array_equal(v['labels'],parent) or np.array_equal(v['labels'],1-parent) for v in output)
    return output,dict(atom_count=k,atom_populations=counts.tolist(),
        quotient_edge_weights=coarse.tolist(),quotient_internal_edges_retained_for_volumes=True,
        candidate_count=len(output),both_parent_partitions_in_search=True,
        atom_scope='Equal binary label pairs; disconnected pieces of the same pair remain tied.')


def choose_split(neighbors,rule,seed):
    a=original.graph(neighbors[:,1:16])
    try:
        metis,metis_cut=original.metis(a,2,seed=seed)
        metis_rejection=None
    except AssertionError:
        metis,metis_cut=None,None
        metis_rejection='Original METIS two-part/cut validation failed.'
    pagerank,pagerank_detail=walk.choose_split(neighbors,rule)
    if metis is None and pagerank is None:
        return None,dict(accepted=False,metis_rejection=metis_rejection,pagerank=pagerank_detail,
            rejection='Neither parent proposal is available.')
    first=metis if metis is not None else pagerank
    second=pagerank if pagerank is not None else first
    options,quotient=candidates(a,first,second)
    options.sort(key=lambda v:(v['conductance'],-v['benefit'],v['cut'],v['mask']))
    tried=[]
    for option in options:
        labels=option['labels']
        accepted,coverage=diagnostics(neighbors,labels,minimum=rule['minimum'],
            retention=rule['retention'],tail=rule['tail'])
        detail={k:v for k,v in option.items() if k!='labels'}
        detail.update(accepted=accepted,coverage=coverage);tried.append(detail)
        if accepted:
            return labels,dict(accepted=True,selected=detail,attempted=tried,
                quotient=quotient,metis_cut=metis_cut,metis_rejection=metis_rejection,pagerank=pagerank_detail,
                source_graph='Original symmetric source15 directed-multiplicity weights; no edge reweighting.')
    return None,dict(accepted=False,attempted=tried,quotient=quotient,metis_cut=metis_cut,
        metis_rejection=metis_rejection,pagerank=pagerank_detail,
        rejection='No atom regrouping passes the unchanged source-retention, tail, minimum-population and exact-prefix gates.')


def proposals(world,indices,lo,hi,rule,seed):
    """All costs use references only; source positives stay the original parent15."""
    n=len(world);source=indices[:,1:16];nodes=[]
    def descend(rows,neighbors,lower,upper,depth):
        ix=len(nodes);value=world[rows].copy() if depth==0 else pack_cell(world[rows],lower,upper)
        mapping=np.full(n,-1,np.int32);mapping[rows]=np.arange(len(rows));positive=mapping[source[rows]]
        score=recall(value,positive)
        node=dict(rows=rows,coordinates=value,source_recall=score,lower=lower,upper=upper,
            depth=depth,population=len(rows),score_sum=float(score.sum()),children=None,
            source15_retained_fraction=float((positive>=0).mean()),prefix_width=neighbors.shape[1])
        nodes.append(node)
        if depth>=rule['max_depth'] or len(rows)<2*rule['minimum']:return ix
        labels, split = choose_split(neighbors, rule, seed+ix)
        accepted = labels is not None
        node.update(split_accepted=accepted, recombination=split)
        if not accepted:
            return ix
        node.update(cut=split['selected']['cut'], split_diagnostics=split['selected']['coverage'])
        axis=int(np.argmax(upper-lower))
        if world[rows[labels==0],axis].mean()>world[rows[labels==1],axis].mean():labels=1-labels
        threshold=float(lower[axis]+(labels==0).mean()*(upper[axis]-lower[axis]));children=[]
        for side in range(2):
            take,child_neighbors=restrict_prefix(neighbors,labels,side)
            child_lo,child_hi=lower.copy(),upper.copy()
            if side==0:child_hi[axis]=threshold
            else:child_lo[axis]=threshold
            children.append(descend(rows[take],child_neighbors,child_lo,child_hi,depth+1))
        node.update(children=children,axis=axis,threshold=threshold)
        return ix
    descend(np.arange(n,dtype=np.int32),indices,np.asarray(lo,np.float64),np.asarray(hi,np.float64),0)
    def cuts(i):
        result=[[i]];children=nodes[i]['children']
        if children:
            result += [a+b for a in cuts(children[0]) for b in cuts(children[1])]
        return result
    options=[]
    for leaves in cuts(0):
        score=sum(nodes[j]['score_sum'] for j in leaves)
        loss=max(0.,nodes[0]['score_sum']-score)
        benefit=n*n-sum(nodes[j]['population']**2 for j in leaves)
        assert benefit>=0
        options.append(dict(leaves=leaves,loss_sum=loss,score_sum=score,loading_benefit_sum=benefit,
            source15_retained_fraction=sum(nodes[j]['source15_retained_fraction']*nodes[j]['population'] for j in leaves)/n))
    assert options[0]['loss_sum']==options[0]['loading_benefit_sum']==0
    return nodes,options


def qualify():
    from .common import ROOT,Path,bind,read,immutable,now
    from experiments.openalex_windows_20261024.atlas_partition_v2 import VENDOR
    expected=inspect.getsource(proposals).replace('choose_split(neighbors, rule, seed+ix)',
        'choose_split(neighbors, rule)').replace('recombination=split','pagerank_sweep=split')
    assert expected==inspect.getsource(hierarchy.proposals)
    rng=np.random.default_rng(1425);witnesses=[]
    for n in [8,12,20]:
        for case in range(4):
            dense=np.triu(rng.integers(0,4,(n,n)),1);dense=dense+dense.T
            # A cycle makes every nontrivial assignment have nonzero volume.
            for i in range(n):dense[i,(i+1)%n]=dense[(i+1)%n,i]=1
            p=rng.integers(0,2,n,dtype=np.int32);q=rng.integers(0,2,n,dtype=np.int32)
            p[:2]=[0,1];q[-2:]=[0,1]
            values,detail=candidates(csr_matrix(dense),p,q)
            observed=set()
            for value in values:
                labels=value['labels'];observed.add(labels.tobytes())
                scalar=sum(int(dense[i,j]) for i in range(n) for j in range(i+1,n) if labels[i]!=labels[j])
                assert value['cut']==scalar
                volume=min(dense[labels==0].sum(),dense[labels==1].sum())
                assert value['conductance']==scalar/volume
                assert value['benefit']==int((labels==0).sum()*(labels==1).sum())
            cells=np.unique(np.column_stack((p,q)),axis=0)
            independent=set()
            for bits in itertools.product([0,1],repeat=len(cells)):
                if len(set(bits))==1:continue
                labels=np.array([bits[next(i for i,c in enumerate(cells) if np.array_equal(c,[x,y]))] for x,y in zip(p,q)],np.int32)
                if bits[0]:labels=1-labels
                independent.add(labels.tobytes())
            assert observed==independent
            replay,other=candidates(csr_matrix(dense),1-p,q)
            assert sorted((v['cut'],v['benefit']) for v in replay)==sorted((v['cut'],v['benefit']) for v in values)
            perm=rng.permutation(n)
            replay,_=candidates(csr_matrix(dense[perm][:,perm]),p[perm],q[perm])
            assert sorted((v['cut'],v['benefit']) for v in replay)==sorted((v['cut'],v['benefit']) for v in values)
            witnesses.append(dict(vertices=n,case=case,atoms=detail['atom_count'],candidates=len(values),
                exact_scalar_cuts_and_conductances=True,exhaustive_atom_assignments=True,
                parent_label_and_row_permutation_invariant_objectives=True))
    # Neither parent finds the zero-cut grouping; their four atoms do.
    groups=np.repeat(np.arange(4),5);p=(groups//2).astype(np.int32);q=(groups%2).astype(np.int32)
    truth=np.isin(groups,[0,3]).astype(np.int32)
    dense=(truth[:,None]==truth[None,:]).astype(np.int32);np.fill_diagonal(dense,0)
    values,detail=candidates(csr_matrix(dense),p,q)
    best=min(values,key=lambda v:(v['conductance'],-v['benefit'],v['cut'],v['mask']))
    assert best['cut']==0 and not best['inherited_parent'] and best['benefit']==100
    assert min(v['cut'] for v in values if v['inherited_parent'])==50
    n=128;rows=np.arange(n)
    neighbors=np.stack([np.r_[i,np.delete(np.arange(i//16*16,(i//16+1)*16),i%16),rows[rows//16!=i//16]] for i in rows]).astype(np.int32)
    world=rng.uniform(.1,.9,(n,2));rule=dict(max_depth=2,minimum=16,retention=.9,tail=.5,
        pagerank_seeds=4,pagerank_alphas=[.15,.03],prefixes_per_sweep=16)
    nodes,options=proposals(world,neighbors,np.zeros(2),np.ones(2),rule,42)
    again,again_options=proposals(world,neighbors,np.zeros(2),np.ones(2),rule,42)
    assert len(nodes)==len(again)==7 and options==again_options
    np.testing.assert_array_equal(nodes[0]['coordinates'],world)
    np.testing.assert_array_equal(nodes[0]['source_recall'],recall(world,neighbors[:,1:16]))
    for node,other in zip(nodes,again):
        for key in ['rows','coordinates','source_recall','lower','upper']:np.testing.assert_array_equal(node[key],other[key])
        if node['children']:
            kept=node['rows'];near=neighbors[kept]
            mapping=np.full(n,-1,np.int32);mapping[kept]=np.arange(len(kept))
            allowed=mapping[near]>=0;width=int(allowed.sum(axis=1).min())
            prefix=mapping[np.take_along_axis(near,np.argsort(~allowed,axis=1,kind='stable')[:,:width],axis=1)]
            labels=np.full(len(kept),-1,np.int32)
            for side,c in enumerate(node['children']):labels[mapping[nodes[c]['rows']]]=side
            assert (labels>=0).all()
            ok,_=diagnostics(prefix,labels,minimum=16,retention=.9,tail=.5);assert ok
    for option in options:
        leaves=[nodes[j] for j in option['leaves']]
        np.testing.assert_array_equal(np.sort(np.concatenate([v['rows'] for v in leaves])),rows)
        np.testing.assert_allclose(sum(np.prod(v['upper']-v['lower']) for v in leaves),1,atol=1e-14,rtol=0)
        for v in leaves:assert ((v['coordinates']>=v['lower'])&(v['coordinates']<v['upper'])).all()
    pq=ROOT/'reports/pagerank-window-qualification-v2.json';assert read(pq)['status']=='passed'
    immutable(ROOT/'reports/recombine-windows-qualification-v1.json',dict(status='passed',core=bind(Path(__file__)),
        hierarchy=bind(Path(hierarchy.__file__)),numerical_dependencies=[bind(Path(walk.__file__)),bind(Path(original.__file__))],
        vendor=[bind(p) for p in sorted(VENDOR.rglob('*')) if p.is_file() and p.suffix in ['.py','.so']],
        cut_enumeration=witnesses,new_grouping_fixture=dict(best_parent_cut=50,recombined_cut=0),
        hierarchy_source_matches_inherited_except_cut_call_and_metadata=True,
        recursive_nodes=len(nodes),every_basis_exact_rows_area_and_half_open_containment=True,
        exact_recursive_source_prefix_gates=True,inherited_pagerank_qualification=bind(pq),
        literature='https://arxiv.org/pdf/1110.0477',source_data_read=False,registered_scientific_round=False,
        adaptation='Enumerate every nontrivial bipartition of at most four METIS/PageRank binary-label intersection atoms. Original directed-multiplicity graph weights determine conductance; original neighbor-retention gates decide feasibility. This coarser-than-connected-overlay search is not KaFFPaE or a multilevel evolutionary algorithm.',
        completed_utc=now()))
    print('Binary partition recombination qualified on synthetic graphs')


if __name__=='__main__':qualify()
