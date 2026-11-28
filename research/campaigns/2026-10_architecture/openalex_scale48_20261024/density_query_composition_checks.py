"""Independent literal reference-radius and restricted-ranking checks for R57."""
from fractions import Fraction
import numpy as np
from . import density_query_composition_core as core
from .query_window_fusion_checks import literal_recall,rejected
from experiments.benchmark_20261019.truth import array_sha256


def core_oracles():
    rng=np.random.default_rng(57026);radius_checks=score_checks=permutations=canonical=0
    for mode in ['random','grid','duplicates','collapsed']:
        points=rng.uniform(-1,1,(64,2)) if mode=='random' else rng.integers(-4,5,(64,2)).astype(float)/4
        if mode=='duplicates':points[:24]=points[0]
        if mode=='collapsed':points[:]=0
        expected=[]
        for i,q in enumerate(points):
            ds=[(float(p[0])-float(q[0]))**2+(float(p[1])-float(q[1]))**2 for j,p in enumerate(points) if i!=j]
            expected.append(sorted(ds)[14])
        raw,effective,detail=core.radii(points,workers=1,chunk=7)
        np.testing.assert_allclose(raw,expected,rtol=2e-15,atol=0)
        positive=raw[raw>0];floor=max(np.finfo(float).tiny,1e-6*float(np.median(positive))) if len(positive) else 1.
        np.testing.assert_array_equal(effective,np.maximum(raw,floor));assert detail['floor']==floor
        raw2,effective2,_=core.radii(points,workers=2,chunk=64)
        np.testing.assert_array_equal(raw,raw2);np.testing.assert_array_equal(effective,effective2)
        perm=rng.permutation(len(points));r,e,_=core.radii(points[perm],workers=1,chunk=13)
        np.testing.assert_array_equal(r,raw[perm]);np.testing.assert_array_equal(e,effective[perm]);radius_checks+=1
    for mode in ['random','duplicates','collapsed','self']:
        n=512;refs=rng.integers(-8,9,(n,2)).astype(float)/8
        if mode=='duplicates':refs[10:80]=refs[2]
        if mode=='collapsed':refs[:]=0
        queries=rng.integers(-8,9,(1,2)).astype(float)/8
        ids=rng.permutation(n).astype(np.int64)+1000;qi=int(ids[7]) if mode=='self' else 999999
        positions=np.r_[np.arange(96),np.arange(200,260)].astype(np.int64)
        truthpos=np.r_[np.arange(10,24),300,301].astype(np.int64);weights=np.r_[np.ones(14),.5,.5]
        # Exact powers avoid transcendental-rounding ambiguity in the literal oracle.
        radii=np.power(16.,rng.integers(-2,3,n));radii[:20]=1
        truth=dict(offsets=np.array([0,16]),ids=ids[truthpos],weights=weights,query_ids_sha256=array_sha256(np.array([qi],np.int64)),reference_ids_set_sha256=array_sha256(np.sort(ids)))
        for p in core.POLICIES:
            result=core.score_view(p,queries,refs[positions],positions,ids,truthpos,weights,qi,radius_squared=radii[positions])
            eligible=positions[ids[positions]!=qi]
            keys=np.array([sum((float(v[j])-float(queries[0,j]))**2 for j in range(2))/(float(radii[pos])**p['exponent'] if p['kind']=='local_scale' else 1.) for pos,v in zip(eligible,refs[eligible])])
            expected,g,t=literal_recall(keys,eligible,truthpos,weights,result['actual_budget'])
            np.testing.assert_allclose(result['recall'],expected,rtol=0,atol=2e-16)
            np.testing.assert_array_equal(result['rank_strictly_closer'],g);np.testing.assert_array_equal(result['rank_tie_count'],t)
            selected=sorted(range(len(keys)),key=lambda i:(keys[i],int(ids[eligible[i]])))[:15]
            np.testing.assert_array_equal(result['retrieval_top15_reference_positions'],eligible[selected]);np.testing.assert_array_equal(result['retrieval_top15_order_key'],keys[selected]);score_checks+=1
            perm=rng.permutation(len(positions));pos=positions[perm]
            again=core.score_view(p,queries,refs[pos],pos,ids,truthpos,weights,qi,radius_squared=radii[pos])
            for k,v in result.items():np.testing.assert_array_equal(v,again[k])
            permutations+=1
            if p['kind']=='distance':
                dense=core.old.metrics.score_exact(queries,refs,np.array([qi],np.int64),ids,truth,eligible_offsets=np.array([0,len(positions)]),eligible_ids=ids[positions],budgets=core.old.metrics.PRIMARY_BUDGETS,scaled_fractions=core.old.metrics.SCALED_FRACTIONS)
                for k,v in result.items():
                    old=core.TOP_FIELDS.get(k,k);expected=dense[old] if k in ['rank_strictly_closer','rank_tie_count'] else dense[old][0]
                    np.testing.assert_array_equal(v,expected)
                canonical+=1
    for bad in [np.zeros((15,2)),np.full((16,2),np.nan),np.zeros((16,3))]:rejected(lambda b=bad:core.radii(b))
    p=core.POLICIES[-1]
    for bad in [np.zeros(3),np.ones(2),np.array([1.,np.nan,1.])]:rejected(lambda b=bad:core.ordering(p,np.zeros((1,2)),np.zeros((3,2)),b))
    rejected(lambda:core.radii(np.zeros((16,2)),workers=5))
    return dict(independent_all_point_radius_oracles=radius_checks,exact_chunk_worker_and_permutation_replays=radius_checks,
        literal_policy_score_oracles=score_checks,canonical_distance_scorer_oracles=canonical,reference_permutation_replays=permutations,
        invalid_inputs_rejected=7,source_ties_full_population_budgets_self_exclusion_and_degenerate_radii_checked=True)
