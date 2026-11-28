"""Conditional error overlap for the registered capacity/support pairs."""
from .common import *
from .jobs import spec, enqueue
from . import contrasts, profiles, main_fits
import numpy as np
from scipy.stats import spearmanr
import sys, time

REG = ROOT/'registrations/U1-capacity-error-agreement-v1.json'
BUDGETS = [15, 250, 2000]
PAIRS = {k: v for k, v in contrasts.CONTRASTS.items() if k != 'width_support_interaction'}


def register():
    inputs = [__file__, contrasts.__file__, profiles.__file__]
    immutable(REG, dict(status='registered', experiment_id='UC-U1-capacity-error-agreement-v1', created_utc=now(),
        campaign=bind(ROOT/'campaign.json'), parent=bind(contrasts.REG), sources=[bind(p) for p in inputs],
        rationale='The four-cell capacity contrast reports paired means but its two-input agreement branch does not populate the width/support axes. This supplemental diagnostic closes that reporting gap without changing any prior result.',
        scope='All four prospective width/support pairs, both spaces, full common horizon, same clean1M references and4096 development queries. Fixed-fit query uncertainty only; no seed/draw universality inference.',
        measurements='Query recovery correlation, stable-ID map-top15 overlap, joint/unique zero-recovery fractions and source-target recovery overlap at B15/B250/B2000. Complete source weights and map-rank tie intervals retained.',
        ties='A target inclusion probability is clip((B-strictly_closer)/tie_count,0,1). Without specifying cross-map random tie coupling, joint and union recovery are Frechet bounds. They are exact when all target inclusions are0/1. Same-map arbitrary coupling bounds are not misreported as actual independent performance.',
        interpretation='Union is a complementary-error diagnostic for two candidate lists, costing up to2B candidates; it is neither a fixed-B ensemble result nor a trained retrieval policy. No promotion or new gate.',
        inference='2000 conditional family-bootstrap intervals for per-query joint/union/unique mass and zero-event fractions. Correlations descriptive; no multiplicity-corrected or fit-variation claim.',
        resources=dict(each_job_seconds=1200, threads=2, memory_gib=4, disk_gib=.02)))
    for ds in ['openalex','monet']:
        paths=[contrasts.score_path(ds,n,w,main_fits.LONG,'clean',1000000) for n,w in contrasts.CELLS]
        enqueue(spec('19-error-agreement-'+ds, MODULE+'.error_agreement', ['run',ds], threads=2, memory=4, seconds=1200, disk=.02,
            outputs=[ROOT/'error-agreement'/(ds+'-v1.json')], card='U1', experiment='UC-U1-capacity-error-agreement-v1', registration=REG, sources=inputs),
            [dict(path=str(p),status='complete') for p in paths])


def inclusion(a, budget):
    g=a['rank_strictly_closer']; t=a['rank_tie_count']; good=(g>=0)&(t>0)
    p=np.zeros(len(g),np.float64)
    p[good]=np.clip((budget-g[good])/t[good],0,1)
    return p


def event_bounds(pa,pb):
    joint_lo=np.maximum(0,pa+pb-1); joint_hi=np.minimum(pa,pb)
    union_lo=np.maximum(pa,pb); union_hi=np.minimum(1,pa+pb)
    return [joint_lo,joint_hi,union_lo,union_hi,pa-joint_hi,pa-joint_lo,pb-joint_hi,pb-joint_lo]


def qualify():
    pa=np.array([1.,0.,1.,0.]);pb=np.array([1.,1.,0.,0.])
    bounds=event_bounds(pa,pb)
    np.testing.assert_array_equal(bounds[0],[1,0,0,0]);np.testing.assert_array_equal(bounds[0],bounds[1])
    np.testing.assert_array_equal(bounds[2],[1,1,1,0]);np.testing.assert_array_equal(bounds[2],bounds[3])
    a={'rank_strictly_closer':np.array([0,10,-1]),'rank_tie_count':np.array([32,1,0])}
    np.testing.assert_array_equal(inclusion(a,15),[15/32,1,0])
    b=event_bounds(np.array([.75]),np.array([.5]));np.testing.assert_array_equal(np.array(b).ravel(),[.25,.5,.75,1,.25,.5,0,.25])
    return dict(binary_overlap=True,fractional_tie_frechet_bounds=True,unavailable_target_exclusion=True)


def run(ds):
    started=time.monotonic();qualification=qualify()
    paths=[contrasts.score_path(ds,n,w,main_fits.LONG,'clean',1000000) for n,w in contrasts.CELLS]
    records,arrays=contrasts.loaded(paths);base=arrays[0]
    er=read(ROOT/'data'/ds/'evaluation-v1/complete.json');q=np.load(checked(er['queries']))
    start,end=er['query_ranges']['dev'];ix=np.flatnonzero((base['query_pack_positions']>=start)&(base['query_pack_positions']<end))
    assert len(ix)==4096
    families=q['families'][base['query_pack_positions'][ix]];offsets=base['truth_offsets'];weights=base['truth_weights']
    assert np.all(np.diff(offsets)>0)
    def mass(p):return np.add.reduceat(p*weights,offsets[:-1])/15
    included=[]
    for a in arrays:
        pp={b:inclusion(a,b) for b in BUDGETS};included.append(pp)
        for b in BUDGETS:
            j=list(a['budget_labels']).index('B'+str(b))
            np.testing.assert_allclose(mass(pp[b]),a['recall'][:,j],rtol=0,atol=1e-12)
    output={};per_query={}
    for name,coef in PAIRS.items():
        ai,bi=coef.index(-1),coef.index(1);a,b=arrays[ai],arrays[bi];entries={}
        top_overlap=np.asarray([len(np.intersect1d(x,y))/15 for x,y in zip(a['map_top15_reference_positions'][ix],b['map_top15_reference_positions'][ix])])
        for budget in BUDGETS:
            pa,pb=included[ai][budget],included[bi][budget];av,bv=mass(pa)[ix],mass(pb)[ix]
            values=np.column_stack([mass(v)[ix] for v in event_bounds(pa,pb)])
            labels=['joint_lo','joint_hi','union_lo','union_hi','only_a_lo','only_a_hi','only_b_lo','only_b_hi']
            za,zb=av==0,bv==0
            values=np.column_stack([values,za&zb,za&~zb,~za&zb,za|zb])
            labels+=['both_zero','a_zero_b_positive','a_positive_b_zero','either_zero']
            if budget==15:values=np.column_stack([values,top_overlap]);labels+=['stable_id_top15_map_overlap']
            ci=profiles.mean_intervals(values,families)
            flat=np.concatenate([np.arange(offsets[k],offsets[k+1]) for k in ix])
            fractional=((pa[flat]>0)&(pa[flat]<1))|((pb[flat]>0)&(pb[flat]<1))
            entries[str(budget)]=dict(means={label:dict(mean=ci['mean'][j],ci95_percentile=ci['ci95_percentile'][j]) for j,label in enumerate(labels)},
                recall_pearson=float(np.corrcoef(av,bv)[0,1]) if min(np.std(av),np.std(bv))>0 else None,
                recall_spearman=float(spearmanr(av,bv).statistic) if min(np.std(av),np.std(bv))>0 else None,
                fraction_of_source_target_entries_with_fractional_map_inclusion=float(np.mean(fractional)),
                candidate_budget_per_map=budget,union_candidate_budget_upper_bound=2*budget,uncertainty=ci['scope'])
            per_query[name+'_'+str(budget)]=values
            per_query[name+'_'+str(budget)+'_columns']=np.asarray(labels)
        output[name]=dict(models=[records[ai]['model'],records[bi]['model']],budgets=entries)
    out=ROOT/'error-agreement';out.mkdir(exist_ok=True);p=out/(ds+'-v1.npz')
    np.savez_compressed(p,query_ids=base['query_ids'][ix],families=families,**per_query)
    immutable(out/(ds+'-v1.json'),dict(status='complete',registration=bind(REG),dataset=ds,queries=len(ix),inputs=[bind(p) for p in paths],
        pairs=output,qualification=qualification,per_query=bind(p),completed_utc=now(),elapsed_seconds=time.monotonic()-started,
        validity='Exact query, source-target, budget and reference identities matched. Reconstructed target-mass means match original scorer to1e-12.',
        mechanism='Conditional error redundancy and complementarity across capacity/support axes. Correlation alone does not identify a causal bottleneck.',
        utility='A union diagnostic may motivate a future cost-matched ensemble test; it does not measure one.',promotion='Not assessed.'))


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
