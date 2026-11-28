"""UNADMITTED synthetic exact-rank/profile qualification, without a CLI.

No dataset or model is opened. A reviewed phase-B numerical stage must supply
the resource bounds and persist results/failures. Synthetic timings never
qualify the mandatory clean1M 32D scoring roster or its full memory peak.
"""
from __future__ import annotations

import copy
import functools
import time
from unittest.mock import patch

import numpy as np

from experiments.benchmark_20261019.truth import array_sha256
from . import architecture_rank_v1 as ranker
from . import architecture_profiles_v1 as profiles


def require(condition,message):
    if not bool(condition):raise AssertionError(message)


def distance_oracle(query,references):
    """Literal full-population ordered FP64 sum; no tree/candidate pruning."""
    query=np.asarray(query,np.float64);references=np.asarray(references,np.float64)
    values=np.zeros(len(references),np.float64)
    for d in range(len(query)):
        difference=references[:,d]-query[d]
        term=difference*difference
        values=term if d==0 else values+term
    return values


def truth_fixture(query_ids,reference_ids,*,query_families=None,reference_families=None):
    """Declared source geometry uses each reference's ordinal stable ID.

    Queries are at a separate source coordinate below every reference. Their
    first 15 legal stable IDs are exact source nearest neighbors, regardless
    of the deliberately different display geometry supplied to the ranker.
    """
    qi=np.asarray(query_ids,np.int64);ri=np.asarray(reference_ids,np.int64)
    ids=[];offsets=[0];counts=[];cutoffs=[]
    for q in range(len(qi)):
        legal=ri!=qi[q]
        if query_families is not None:legal &= np.asarray(reference_families)!=query_families[q]
        selected=np.sort(ri[legal]);require(len(selected)>=15,'Fixture needs full source denominator')
        ids.extend(selected[:15]);offsets.append(len(ids));counts.append(len(selected));cutoffs.append(float(selected[14]+1)**2)
    return dict(offsets=np.asarray(offsets,np.int64),ids=np.asarray(ids,np.int64),weights=np.ones(len(ids)),
        eligible_counts=np.asarray(counts,np.int64),cutoff=np.asarray(cutoffs),
        query_ids_sha256=array_sha256(qi),reference_ids_set_sha256=array_sha256(np.sort(ri)),
        metric='synthetic-source-ordinal-squared-euclidean',backend='independent-stable-ID-source-oracle',
        distance_arithmetic='FP64',tie_policy='all equal source-cutoff weights; fixture source distances are distinct')


def exhaustive_oracle(qm,rm,qi,ri,truth,*,qf=None,rf=None,qc=None,rc=None):
    strict=np.full(len(truth['ids']),-1,np.int64);ties=np.zeros(len(strict),np.int64)
    top=np.full((len(qi),min(15,len(ri))),-1,np.int64);top_distance=np.full(top.shape,np.inf)
    counts=np.zeros(len(qi),np.int64);lookup={int(v):i for i,v in enumerate(ri)}
    for q in range(len(qi)):
        legal=ri!=qi[q]
        if qf is not None:legal &= rf!=qf[q]
        if qc is not None:legal &= rc==qc[q]
        distances=distance_oracle(qm[q],rm);positions=np.flatnonzero(legal);counts[q]=len(positions)
        ordered=positions[np.lexsort((ri[positions],distances[positions]))][:15]
        top[q,:len(ordered)]=ordered;top_distance[q,:len(ordered)]=distances[ordered]
        for e in range(truth['offsets'][q],truth['offsets'][q+1]):
            pos=lookup[int(truth['ids'][e])]
            if legal[pos]:
                strict[e]=np.count_nonzero(legal&(distances<distances[pos]))
                ties[e]=np.count_nonzero(legal&(distances==distances[pos]))
    return dict(rank_strictly_closer=strict,rank_tie_count=ties,
                map_top15_reference_positions=top,map_top15_distance_squared=top_distance,eligible_reference_count=counts)


def compare_rank(rank,oracle):
    for key,value in oracle.items():require(np.array_equal(rank[key],value),'Exact exhaustive parity failed: '+key)


def compare_profile(profile,oracle,qi,ri,truth,rounding):
    nominal=[15,250,2000]+[int(np.ceil(len(ri)*f)) if rounding=='ceil' else int(np.floor(len(ri)*f+.5)) for f in (.0001,.001,.01)]
    require(np.array_equal(profile['budgets'],nominal),'Fraction denominator/rounding changed')
    require(np.array_equal(profile['requested_budget'],np.broadcast_to(nominal,(len(qi),6))),'Requested budget array differs')
    expected_actual=np.minimum(np.asarray(nominal)[None,:],oracle['eligible_reference_count'][:,None])
    require(np.array_equal(profile['actual_budget'],expected_actual),'Clipped actual budget differs')
    for q in range(len(qi)):
        expected_c=0.;expected_r=np.zeros(6)
        for e in range(truth['offsets'][q],truth['offsets'][q+1]):
            lo=oracle['rank_strictly_closer'][e];count=oracle['rank_tie_count'][e];weight=truth['weights'][e]
            if lo<0:continue
            expected_c+=weight/15
            for j,budget in enumerate(nominal):
                available=min(budget,int(oracle['eligible_reference_count'][q]))
                credit=min(1.,max(0.,(available-lo)/count))
                expected_r[j]+=weight*credit/15
        require(abs(profile['coverage'][q]-expected_c)<1e-13,'Coverage changed source denominator')
        require(np.allclose(profile['recall'][q],expected_r,rtol=0,atol=1e-13),'Fractional exact-tie credit differs')
        require(abs(profile['excluded_mass'][q]-(1-expected_c))<1e-13,'Excluded source mass differs')
        require(np.allclose(profile['eligible_but_missed'][q],expected_c-expected_r,rtol=0,atol=1e-13),'Eligible missed mass differs')
        if expected_c==0:require(np.isnan(profile['conditional_recall'][q]).all(),'C=0 conditional recall is defined')
        else:require(np.allclose(profile['conditional_recall'][q],expected_r/expected_c,rtol=0,atol=1e-13),'Conditional recall differs')
        categories=np.asarray([expected_r[0],expected_r[1]-expected_r[0],expected_r[2]-expected_r[1],expected_c-expected_r[2],1-expected_c])
        require(np.allclose(profile['categories_15_250_2000_beyond_excluded'][q],categories,rtol=0,atol=1e-13),'Source mass categories differ individually')


def must_reject(function,label):
    try:function()
    except (ValueError,TypeError):return label
    raise AssertionError('Corrupt fixture was accepted: '+label)


def run_fixture_suite():
    started=time.monotonic();checks=[];reports=[]
    for dimensions in (2,32):
        n=271;ri=np.arange(n,dtype=np.int64);qi=np.asarray([n+1,n+2],np.int64)
        # A low-dimensional line embedded into each requested dimension has
        # a nontrivial conservative-radius boundary and a genuinely sparse path.
        rm=np.zeros((n,dimensions));rm[:,0]=np.arange(1,n+1);rm[:,1]=np.arange(n)%3
        if dimensions==32:
            for d in range(2,dimensions):rm[:,d]=(np.arange(n)%7)*(d+1)/128
        qm=np.zeros((2,dimensions));qm[1,0]=np.nextafter(0.,1.)
        truth=truth_fixture(qi,ri);oracle=exhaustive_oracle(qm,rm,qi,ri,truth)
        for mode,fraction in [('sparse',1.),('dense',.0001)]:
            rank=ranker.exact_map_rank_tree(qm,rm,qi,ri,truth,dense_candidate_fraction=fraction,dense_chunk_rows=31)
            compare_rank(rank,oracle)
            dispatch=rank['dispatch']
            # Exact key names are validated against the frozen producer below.
            expected_key='sparse_query_count' if mode=='sparse' else 'dense_query_count'
            require(dispatch[expected_key]==len(qi),'Requested rank dispatch was not exercised')
            for rounding in ('ceil','half_up'):
                profile=profiles.score_from_rank(qi,ri,truth,rank,budget_rounding_rule=rounding)
                compare_profile(profile,oracle,qi,ri,truth,rounding)
            reports.append(dict(case=f'{dimensions}D-{mode}',dispatch=dispatch))
        # Tie radii at exactly one, adjacent representable positions, and an
        # order permutation that changes array positions but not stable IDs.
        rm[:42]=2.**-27;rm[:40,0]=1.;rm[40,0]=np.nextafter(1.,0.);rm[41,0]=np.nextafter(1.,np.inf)
        boundary_distances=distance_oracle(qm[0],rm[:42])
        require(np.all(boundary_distances[:40]==boundary_distances[0]) and
                boundary_distances[40]<boundary_distances[0]<boundary_distances[41],
                'Independent multi-component nextafter boundary fixture collapsed')
        permutation=np.arange(n)[::-1];rr=ri[permutation];mapped=rm[permutation]
        tied=ranker.exact_map_rank_tree(qm,mapped,qi,rr,truth,dense_chunk_rows=17)
        compare_rank(tied,exhaustive_oracle(qm,mapped,qi,rr,truth))
        checks.append(f'{dimensions}D-boundary-ties-and-reordered-reference')

    # More than two production-size chunks: exact ties must include records
    # on both sides of 65,536 and 131,072. Every coordinate dimension is kept.
    n=131103;ri=np.arange(n,dtype=np.int64)[::-1];qi=np.asarray([n+1],np.int64)
    for dimensions in (2,32):
        rm=np.zeros((n,dimensions),np.float32);qm=np.zeros((1,dimensions),np.float32)
        truth=truth_fixture(qi,ri);rank=ranker.exact_map_rank_tree(qm,rm,qi,ri,truth,dense_chunk_rows=65536)
        oracle=exhaustive_oracle(qm,rm,qi,ri,truth);compare_rank(rank,oracle)
        profile=profiles.score_from_rank(qi,ri,truth,rank,budget_rounding_rule='ceil')
        compare_profile(profile,oracle,qi,ri,truth,'ceil');checks.append(f'{dimensions}D-large-cross-chunk-tie')

    # Source-cutoff ties are a different measure from display-distance ties.
    # Five strict source neighbors plus twenty half-weight boundary neighbors.
    n=121;ri=np.arange(n,dtype=np.int64);qi=np.asarray([n+1],np.int64)
    qc=np.zeros(1,np.int64);rc=ri%2
    weighted=truth_fixture(qi,ri)
    weighted.update(offsets=np.asarray([0,25],np.int64),ids=ri[:25].copy(),weights=np.r_[np.ones(5),np.full(20,.5)],
        cutoff=np.asarray([36.]),metric='synthetic-five-strict-twenty-cutoff-tied',
        tie_policy='Five source distances 1..5; twenty distance-6 ties each receive 10/20; others farther.')
    for dimensions in (2,32):
        qm=np.zeros((1,dimensions));rm=np.zeros((n,dimensions));rm[:,0]=ri+1
        oracle=exhaustive_oracle(qm,rm,qi,ri,weighted,qc=qc,rc=rc)
        for mode,fraction in [('sparse',1.),('dense',.0001)]:
            forced=functools.partial(ranker.exact_map_rank_tree,dense_candidate_fraction=fraction,dense_chunk_rows=11)
            # Same real chart dispatcher, with only its permitted tree dispatch
            # threshold fixed by this qualification case. No scorer is replaced.
            with patch.object(profiles,'exact_map_rank_tree',forced):
                rank=profiles.point_window_rank(qm,rm,qi,ri,weighted,query_charts=qc,reference_charts=rc)
            compare_rank(rank,oracle)
            key='sparse_query_count' if mode=='sparse' else 'dense_query_count'
            require(rank['chart_dispatch']['0'][key]==1,'Weighted partial-window branch was not exercised')
            profile=profiles.score_from_rank(qi,ri,weighted,rank,query_charts=qc,reference_charts=rc,budget_rounding_rule='ceil')
            compare_profile(profile,oracle,qi,ri,weighted,'ceil')
            require(abs(profile['coverage'][0]-8/15)<1e-13,'Partially eligible source-cutoff mass was renormalized')
            checks.append(f'{dimensions}D-source-cutoff-weights-partial-window-{mode}')

    n=161;ri=np.arange(n,dtype=np.int64);qi=np.asarray([2,n+2,n+3,n+4],np.int64)
    rf=ri//3;qf=np.asarray([rf[2],rf[17],999,1000],np.int64)
    rc=ri%5;qc=np.asarray([rc[2],1,9,4],np.int64)
    # The final window has fewer than 15 eligible records, exercising padding.
    rc[rc==4]=3;rc[-6:]=4
    rm=np.column_stack((ri%11,ri//11)).astype(np.float64);qm=np.zeros((len(qi),2))
    truth=truth_fixture(qi,ri,query_families=qf,reference_families=rf)
    rank=profiles.point_window_rank(qm,rm,qi,ri,truth,query_families=qf,reference_families=rf,query_charts=qc,reference_charts=rc)
    oracle=exhaustive_oracle(qm,rm,qi,ri,truth,qf=qf,rf=rf,qc=qc,rc=rc);compare_rank(rank,oracle)
    def scored(t=truth,r=rank,query_charts=qc,references=ri):
        return profiles.score_from_rank(qi,references,t,r,query_families=qf,reference_families=rf,
            query_charts=query_charts,reference_charts=rc,budget_rounding_rule='ceil')
    profile=scored();compare_profile(profile,oracle,qi,ri,truth,'ceil')
    checks.append('whole-family-point-window-empty-and-short-view')
    corruption=[]
    for label,change in [('duplicate-truth',lambda t:t['ids'].__setitem__(1,t['ids'][0])),
        ('self-truth',lambda t:t['ids'].__setitem__(0,qi[0])),
        ('oversized-truth-weight',lambda t:t['weights'].__setitem__(slice(0,2),[1.5,.5]))]:
        damaged=copy.deepcopy(truth);change(damaged)
        corruption.append(must_reject(lambda:profiles.point_window_rank(qm,rm,qi,ri,damaged,
            query_families=qf,reference_families=rf,query_charts=qc,reference_charts=rc),label))
    changed_chart=qc.copy();changed_chart[0]=(changed_chart[0]+1)%5
    corruption.append(must_reject(lambda:profiles.point_window_rank(qm,rm,qi,ri,truth,
        query_families=qf,reference_families=rf,query_charts=changed_chart,reference_charts=rc),'stable-ID-chart-conflict'))
    corruption.append(must_reject(lambda:scored(references=ri[::-1]),'ordered-reference-binding'))
    eligible_entry=int(np.flatnonzero(rank['rank_strictly_closer']>=0)[0])
    for label,change in [('negative-distance',lambda r:r['map_top15_distance_squared'].__setitem__((0,0),-1.)),
        ('top15-gap',lambda r:r['map_top15_reference_positions'].__setitem__((0,0),-1)),
        ('bad-tail',lambda r:r['map_top15_distance_squared'].__setitem__((2,0),0.)),
        ('rank-outside-view',lambda r:r['rank_strictly_closer'].__setitem__(eligible_entry,n+1))]:
        damaged=copy.deepcopy(rank);change(damaged);corruption.append(must_reject(lambda:scored(r=damaged),label))
    damaged=copy.deepcopy(rank)
    damaged['map_top15_reference_positions'][0,:2]=damaged['map_top15_reference_positions'][0,1::-1]
    damaged['map_top15_distance_squared'][0,:2]=damaged['map_top15_distance_squared'][0,1::-1]
    corruption.append(must_reject(lambda:scored(r=damaged),'top15-order'))

    fixed=copy.deepcopy(truth);fixed.update(scope='fixed_original_truth_competition',
        original_truth_binding={'path':'synthetic-original','sha256':'a'*64,'reference_ids_set_sha256':array_sha256(ri[:100])},
        registered_density_pair={'id':'synthetic-density-v1','populations':[100,n]})
    fixed['eligible_counts']=np.asarray([np.count_nonzero((ri[:100]!=qi[q])&(rf[:100]!=qf[q])) for q in range(len(qi))],np.int64)
    fixed_rank=profiles.point_window_rank(qm,rm,qi,ri,fixed,query_families=qf,reference_families=rf,query_charts=qc,reference_charts=rc)
    fixed_profile=profiles.score_from_rank(qi,ri,fixed,fixed_rank,query_families=qf,reference_families=rf,
        query_charts=qc,reference_charts=rc,budget_rounding_rule='ceil',truth_scope='fixed_original_truth_competition')
    retained=copy.deepcopy(fixed_profile['original_truth_binding']);frozen_identity=fixed_rank['truth_identity']
    fixed['original_truth_binding']['sha256']='b'*64
    require(fixed_rank['truth_identity']==frozen_identity and fixed_profile['original_truth_binding']==retained,'Mutable provenance changed retained identity')
    corruption.append(must_reject(lambda:profiles.score_from_rank(qi,ri,fixed,fixed_rank,
        query_families=qf,reference_families=rf,query_charts=qc,reference_charts=rc,
        budget_rounding_rule='ceil',truth_scope='fixed_original_truth_competition'),'mutated-original-provenance'))
    return dict(status='passed',checks=checks,dispatch_cases=reports,rejected_corruptions=corruption,
                wall_seconds=time.monotonic()-started,
                scope='Synthetic rank/profile parity only; no full-reference clean1M 32D cost or scientific qualification.')
