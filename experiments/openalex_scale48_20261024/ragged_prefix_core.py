"""Preserve each row's exact ordered prefix through hierarchical filtering.

Trailing -1 entries are storage padding, never neighbors. The first sixteen
entries remain valid: self followed by fifteen exact in-node neighbors.
"""
import numpy as np
from . import adaptive_reference_core as metis_core
from . import adaptive_pagerank_core as hierarchy
from . import pagerank_windows_core as walk
from .motif_windows_core import injected
from experiments.openalex_windows_20261024.joint_adaptive_core import diagnostics as dense_diagnostics


def valid_prefix(indices):
    n=len(indices)
    assert indices.ndim==2 and indices.shape[1]>=16
    assert np.all((indices>=-1)&(indices<n))
    np.testing.assert_array_equal(indices[:,0],np.arange(n))
    mask=indices>=0
    assert mask[:,:16].all()
    assert np.all(np.diff(mask.astype(np.int8),axis=1)<=0)
    assert not np.any(indices[:,1:]==np.arange(n)[:,None])
    return mask


def diagnostics(indices,labels,minimum=512,retention=.9,tail=.5):
    mask=valid_prefix(indices);labels=np.asarray(labels)
    assert labels.shape==(len(indices),) and set(np.unique(labels))=={0,1}
    positive=indices[:,1:16]
    kept=(labels[positive]==labels[:,None]).mean(axis=1)
    candidates=indices[:,1:];valid=mask[:,1:]
    available=(valid&(labels[np.maximum(candidates,0)]==labels[:,None])).sum(axis=1)
    records=[]
    for side in range(2):
        rows=np.flatnonzero(labels==side);bottom=max(1,int(np.ceil(len(rows)*.1)))
        records.append(dict(population=len(rows),mean=float(kept[rows].mean()),
            bottom_decile_mean=float(np.sort(kept[rows])[:bottom].mean()),
            minimum_available=int(available[rows].min())))
    accepted=all(r['population']>=minimum and r['mean']>=retention and
        r['bottom_decile_mean']>=tail and r['minimum_available']>=15 for r in records)
    return bool(accepted),records


def restrict_prefix(indices,labels,side):
    valid_prefix(indices)
    take=np.flatnonzero(labels==side)
    mapping=np.full(len(labels),-1,np.int32);mapping[take]=np.arange(len(take))
    near=indices[take];keep=(near>=0)&(labels[np.maximum(near,0)]==side)
    lengths=keep.sum(axis=1);assert lengths.min()>=16
    width=int(lengths.max())
    order=np.argsort(~keep,axis=1,kind='stable')[:,:width]
    chosen=np.take_along_axis(near,order,axis=1)
    mask=np.arange(width)[None,:]<lengths[:,None]
    result=np.where(mask,mapping[np.maximum(chosen,0)],-1).astype(np.int32)
    valid_prefix(result)
    return take,result


def metis_proposals(world,indices,lo,hi,rule,seed):
    return injected(metis_core.proposals,restrict_prefix=restrict_prefix,
        diagnostics=diagnostics)(world,indices,lo,hi,rule,seed)


def choose_split(indices,rule):
    return injected(walk.choose_split,diagnostics=diagnostics)(indices,rule)


def pagerank_proposals(world,indices,lo,hi,rule,seed):
    return injected(hierarchy.proposals,restrict_prefix=restrict_prefix,
        choose_split=choose_split)(world,indices,lo,hi,rule,seed)


def capped_options(nodes,maximum_depth):
    """Enumerate the same tree cuts, stopping at a shallower depth."""
    n=nodes[0]['population']
    def cuts(i):
        result=[[i]];node=nodes[i]
        if node['children'] and node['depth']<maximum_depth:
            result += [a+b for a in cuts(node['children'][0]) for b in cuts(node['children'][1])]
        return result
    result=[]
    for leaves in cuts(0):
        score=sum(nodes[j]['score_sum'] for j in leaves)
        loss=max(0.,nodes[0]['score_sum']-score)
        benefit=n*n-sum(nodes[j]['population']**2 for j in leaves)
        assert benefit>=0
        result.append(dict(leaves=leaves,loss_sum=loss,score_sum=score,loading_benefit_sum=benefit,
            source15_retained_fraction=sum(nodes[j]['source15_retained_fraction']*nodes[j]['population'] for j in leaves)/n))
    assert result[0]['loss_sum']==result[0]['loading_benefit_sum']==0
    return result


def qualify():
    from .common import ROOT,REPO,Path,bind,immutable,now
    from experiments.openalex_windows_20261024.atlas_partition_v2 import VENDOR
    rng=np.random.default_rng(20261025);checks=[]
    for n,width in [(64,64),(96,80),(128,91)]:
        x=rng.normal(size=(n,11));distance=((x[:,None]-x[None,:])**2).sum(axis=2)
        np.fill_diagonal(distance,-1)
        neighbors=np.argsort(distance,axis=1,kind='stable')[:,:width].astype(np.int32)
        labels=(np.arange(n)>=n//2).astype(np.int32)
        assert diagnostics(neighbors,labels,minimum=16)==dense_diagnostics(neighbors,labels,minimum=16)
        for side in [0,1]:
            rows,actual=restrict_prefix(neighbors,labels,side)
            reverse={int(row):i for i,row in enumerate(rows)}
            for j,row in enumerate(rows):
                expected=[reverse[int(other)] for other in neighbors[row] if labels[other]==side]
                np.testing.assert_array_equal(actual[j,:len(expected)],expected)
                assert (actual[j,len(expected):]==-1).all()
                # Exact conditional top15 agrees with a full source-distance oracle.
                oracle=np.argsort(distance[row,rows],kind='stable')[:16]
                np.testing.assert_array_equal(actual[j,:16],oracle)
            oldrows,old=metis_core.restrict_prefix(neighbors,labels,side)
            np.testing.assert_array_equal(oldrows,rows)
            np.testing.assert_array_equal(old,actual[:,:old.shape[1]])
            for block in [0,1]:
                sublabels=(np.arange(len(rows))>=len(rows)//2).astype(np.int32)
                expected=[]
                for j in np.flatnonzero(sublabels==block):
                    seq=actual[j,actual[j]>=0]
                    expected.append(int((sublabels[seq[1:]]==block).sum()))
                got=diagnostics(actual,sublabels,minimum=1,retention=0,tail=0)[1][block]['minimum_available']
                assert got==min(expected)
        checks.append(dict(n=n,width=width,dense_diagnostic_replay=True,scalar_filter_and_full_distance_top15=True,
            old_uniform_prefix_is_exact_prefix_of_ragged=True,padding_never_counts_as_available=True))
    # Explicit hierarchy where a short row causes other rows to lose usable
    # candidates under the old uniform-width representation.
    n=128;sequences=[]
    for i in range(n):
        own=[j for j in range(i//32*32,(i//32+1)*32) if j!=i]
        other=[j for j in range(i//64*64,(i//64+1)*64) if j//32!=i//32]
        outside=[j for j in range(n) if j//64!=i//64]
        if i==0:seq=own+outside+other
        elif i//32==1:seq=own[:14]+other[:17]+own[14:]+other[17:]+outside
        else:seq=own+other+outside
        sequences.append([i]+seq[:90])
    neighbors=np.array(sequences,np.int32);labels=(np.arange(n)>=64).astype(np.int32)
    rows,old=metis_core.restrict_prefix(neighbors,labels,0)
    rows2,new=restrict_prefix(neighbors,labels,0);np.testing.assert_array_equal(rows,rows2)
    child=(np.arange(64)>=32).astype(np.int32)
    old_accept,old_detail=dense_diagnostics(old,child,minimum=16)
    new_accept,new_detail=diagnostics(new,child,minimum=16)
    assert not old_accept and new_accept and old.shape[1]==32 and new.shape[1]==64
    assert old_detail[1]['minimum_available']==14 and new_detail[1]['minimum_available']==31
    for a,b in zip(old_detail,new_detail):
        for key in ['population','mean','bottom_decile_mean']:assert a[key]==b[key]
    malformed=new.copy();malformed[0,4]=-1
    try:valid_prefix(malformed)
    except AssertionError:pass
    else:raise AssertionError('Padding inside the exact source15 was accepted')
    # A full eight-community fixture reaches depth3. Its depth2 truncation is
    # exactly the independently generated depth2 PageRank hierarchy.
    n=256;rows=np.arange(n)
    neighbors=np.stack([np.r_[i,np.delete(np.arange(i//32*32,(i//32+1)*32),i%32),rows[rows//32!=i//32]] for i in rows]).astype(np.int32)
    world=rng.uniform(.1,.9,(n,2));lo=np.zeros(2);hi=np.ones(2)
    rule=dict(max_depth=3,minimum=16,retention=.9,tail=.5,pagerank_seeds=4,pagerank_alphas=[.15,.03],prefixes_per_sweep=16)
    deep,options=pagerank_proposals(world,neighbors,lo,hi,rule,42)
    assert max(node['depth'] for node in deep)==3 and options==capped_options(deep,3)
    shallow,shallow_options=pagerank_proposals(world,neighbors,lo,hi,dict(rule,max_depth=2),42)
    index={tuple(node['rows']):i for i,node in enumerate(deep)}
    mapping={i:index[tuple(node['rows'])] for i,node in enumerate(shallow)}
    for i,node in enumerate(shallow):
        other=deep[mapping[i]]
        for key in ['coordinates','source_recall','lower','upper']:np.testing.assert_array_equal(node[key],other[key])
        for key in ['population','depth','score_sum','source15_retained_fraction','prefix_width']:assert node[key]==other[key]
    expected=[dict(o,leaves=[mapping[j] for j in o['leaves']]) for o in shallow_options]
    assert expected==capped_options(deep,2)
    for family,oldfn,newfn in [('metis',metis_core.proposals,metis_proposals),('pagerank',hierarchy.proposals,pagerank_proposals)]:
        a,ao=oldfn(world,neighbors,lo,hi,dict(rule,max_depth=2),42)
        b,bo=newfn(world,neighbors,lo,hi,dict(rule,max_depth=2),42)
        assert ao==bo and len(a)==len(b)
        for oldnode,newnode in zip(a,b):
            assert oldnode.keys()==newnode.keys()
            for key in oldnode:
                if isinstance(oldnode[key],np.ndarray):np.testing.assert_array_equal(oldnode[key],newnode[key])
                else:assert oldnode[key]==newnode[key]
    for node in deep:
        assert np.all((node['coordinates']>=node['lower'])&(node['coordinates']<node['upper']))
        assert node['prefix_width']>=16
    immutable(ROOT/'reports/ragged-prefix-qualification-v1.json',dict(status='passed',core=bind(Path(__file__)),
        dependencies=[bind(Path(__file__).with_name(name+'.py')) for name in ['adaptive_reference_core',
            'adaptive_pagerank_core','pagerank_windows_core','motif_windows_core']],
        prior_diagnostic=bind(REPO/'experiments/openalex_windows_20261024/joint_adaptive_core.py'),
        metis_vendor=[bind(p) for p in sorted((VENDOR/'pymetis').glob('*.so'))],
        prefix_fixtures=checks,valid_neighbor_minimum_unchanged=15,
        lost_candidate_fixture=dict(old_width=old.shape[1],new_width=new.shape[1],old=old_detail,new=new_detail,
            old_accept=old_accept,new_accept=new_accept,coverage_and_tail_unchanged=True),
        depth3=dict(nodes=len(deep),options=len(options),depth2_options=len(expected),
            independent_depth2_replays_truncated_depth3=True,half_open_containment=True),
        uniform_full_prefix_metis_and_pagerank_hierarchies_replay_exactly=True,
        malformed_source15_rejected=True,unchanged_root_source_positives_and_rank_loss=True,
        interpretation='Storage retains additional exact candidates; no source-neighbor, coverage, tail, population or loss-budget gate is relaxed. Ragged PageRank depth2 is a strict tree-cut subset of depth3.',
        completed_utc=now()))
    print('Ragged prefix qualification passed, including the lost-candidate witness and depth3/depth2 replay.')


if __name__=='__main__':qualify()
