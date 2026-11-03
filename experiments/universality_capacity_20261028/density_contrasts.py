"""Paired support/capacity and competition contrasts on every frozen density tier."""
from .common import *
from .jobs import spec,enqueue
from . import profiles,contrasts,density_scores
import numpy as np
import sys,time

REG=ROOT/'registrations/U6-density-paired-v1.json'
CELLS=contrasts.CELLS


def path(ds,n,w,policy,refs):
    return ROOT/'density-scores'/f'{ds}-n{n}-w{w}-{policy}-r{refs}.json'


def load(ds,policy,refs,label):
    paths=[path(ds,n,w,policy,refs) for n,w in CELLS];records=[read(p) for p in paths]
    assert all(r['status']=='complete' for r in records)
    arrays=[dict(np.load(checked(r['per_query'][label]))) for r in records];base=arrays[0]
    for r,a in zip(records,arrays):
        assert (r['dataset'],r['reference_policy'],r['reference_rows'],r['update'])==(ds,policy,refs,650874)
        for k in ['query_ids','query_pack_positions','truth_offsets','truth_ids','truth_weights','budget_labels','eligible_reference_count']:
            assert np.array_equal(a[k],base[k]),('unpaired density input',k)
        assert r['truth']==records[0]['truth'] and r['evaluation']==records[0]['evaluation']
    return paths,records,arrays,np.stack([contrasts.features(a) for a in arrays])


def run(ds,policy):
    start=time.monotonic();reg=read(REG)
    for b in reg['sources']:checked(b)
    roster=reg['tiers'][ds][policy];assert roster[0]==1000000
    erp=ROOT/'data'/ds/'evaluation-v1/complete.json';er=read(erp);q=np.load(checked(er['queries']));results={};bindings={};monotonic=[]
    for label in ['current','fixed_1m_targets']:
        basepaths,baserecords,basearrays,baseline=load(ds,policy,1000000,label);last=basearrays
        labels=list(map(str,basearrays[0]['budget_labels']));features=['recall:'+s for s in labels]+['zero:'+s for s in labels]+['inverse:'+str(v) for v in profiles.TARGETS]+['mean_top15_source_excess']
        pos=basearrays[0]['query_pack_positions'];families=q['families'][pos]
        assert len(pos)==1024 and np.array_equal(np.sort(pos),np.sort(q['dense_positions']))
        tiers={}
        for refs in roster:
            paths,records,arrays,data=load(ds,policy,refs,label)
            for i,a in enumerate(arrays):
                for key in ['query_ids','query_pack_positions','budget_labels']:
                    assert np.array_equal(a[key],basearrays[i][key])
                if label=='fixed_1m_targets':
                    for key in ['truth_offsets','truth_ids','truth_weights']:assert np.array_equal(a[key],basearrays[i][key])
                    assert np.all(a['recall'][:,:3]<=last[i]['recall'][:,:3]+1e-12),'Fixed-target tight-budget recovery increased under nested competitors'
                    assert np.all(a['inverse_budget']>=last[i]['inverse_budget']),'Fixed-target required budget decreased under nested competitors'
            entries={};values=[];names=[]
            for name,weights in contrasts.CONTRASTS.items():
                names.append(name);values.append(np.einsum('c,cqf->qf',weights,data))
            for i,(n,w) in enumerate(CELLS):
                names.append(f'density_change_n{n}_w{w}');values.append(data[i]-baseline[i])
            for name,weights in contrasts.CONTRASTS.items():
                names.append('density_change_of_'+name);values.append(np.einsum('c,cqf->qf',weights,data-baseline))
            values=np.stack(values).transpose(1,0,2).reshape(len(pos),-1);ci=profiles.mean_intervals(values,families)
            means=np.asarray(ci['mean']).reshape(len(names),len(features));intervals=np.asarray(ci['ci95_percentile']).reshape(len(names),len(features),2)
            for i,name in enumerate(names):entries[name]={f:dict(mean_change=float(means[i,j]),ci95_percentile=intervals[i,j].tolist()) for j,f in enumerate(features)}
            tiers[str(refs)]=dict(contrasts=entries,families=ci['families'],queries=len(pos),scope=ci['scope'])
            bindings[str(refs)]=[bind(p) for p in paths];last=arrays
        results[label]=dict(feature_order=features,contrast_order=names,tiers=tiers)
        if label=='fixed_1m_targets':monotonic.append(dict(models=len(CELLS),tiers=roster,all_queries_fixed_budget_recall_nonincreasing=True,all_queries_inverse_budget_nondecreasing=True,
            fractional_budgets='Not subject to monotonic recall assertion because candidate count grows with reference population.'))
    immutable(ROOT/'reports'/f'density-paired-{ds}-{policy}-v1.json',dict(status='complete',registration=bind(REG),dataset=ds,reference_policy=policy,
        cell_order=CELLS,coefficients=contrasts.CONTRASTS,reference_tiers=roster,inputs=bindings,evaluation=bind(erp),readouts=results,monotonic_controls=monotonic,
        validity='Identical query IDs/families and exact within-tier truth/budgets verified. Fixed1M target identities are unchanged across nested competitors; per-query monotonic controls pass.',
        mechanism='Width/support effects at each density, density change within each model, and change of the same width/support effect relative to1M competitors. Current targets change withR; fixed targets isolate competition against the original1M neighborhood.',
        utility='All six budgets, zero rates, mean inverse candidate requirements and source-distance severity changes retained. Linked endpoints retain coverage, tails, inverse quantiles, collisions and cost. No uniform-improvement claim follows from a selected mean.',
        promotion='Not assessed; unchanged prior gates, no new threshold or selection.',
        uncertainty='2000 paired query-family bootstrap replicates conditional on fixed fitted maps and finite query/reference roles. No fit/draw, reference-population or simultaneous interval. No paired quantile-difference inference.',
        elapsed_seconds=time.monotonic()-start,completed_utc=now()))


def register():
    assert not REG.exists();tiers={}
    for ds in ['monet','openalex']:
        truth=read(ROOT/'data'/ds/'density-truth-v1/complete.json');tiers[ds]={policy:sorted(v['references'] for v in truth['records'].values() if v['policy']==policy) for policy in ['clean','serving']}
    sources=[__file__,profiles.__file__,contrasts.__file__,density_scores.__file__]
    immutable(REG,dict(status='registered',experiment_id='UC-U6-density-paired-v1',created_utc=now(),campaign=bind(ROOT/'campaign.json'),sources=[bind(p) for p in sources],parent=bind(density_scores.REG),tiers=tiers,
        question='How do support and width effects change under larger reference populations, with current-neighbor and fixed1M-target recovery kept separate?',
        evidence_context='Partial density endpoints have already been exposed. This is an exploratory paired interpretation of the complete frozen U6 roster, not a fresh confirmation or outcome-selected expansion.',
        roster='Both spaces, both clean/serving estimands, all four support1M/4M by width1024/2048 long-horizon CPU-projected maps, every originally registered reference tier and the identical1024 development-density queries. No new model, projection or source search.',
        contrasts=contrasts.CONTRASTS,cell_order=CELLS,
        hypotheses='Capacity/support gains can differ by competitor density and retrieval budget. Fixed-target tight-budget recovery cannot increase under nested competitors; full-panel current targets and fractional budgets are different estimands. Four-cell effects and their changes from1M are all retained.',
        controls='Require exact paired IDs, positions, budgets and within-tier source targets. Fixed-target CSR IDs/weights remain identical across tiers; verify per-query nonincreasing B15/250/2000 and nondecreasing inverse requirements. Unreachable sentinel targets block mean inverse comparisons rather than entering averages.',
        analysis='Reuse the existing fixed profile feature transform and2000 family-bootstrap procedure. Report all mean recovery/zero/inverse/severity contrasts, conditional intervals and endpoint tails/coverage/density/cost links. No multiplicity, fit/draw or quantile-difference claim.',
        resources=dict(jobs=4,each_threads=2,each_memory_gib=4,each_seconds=1200,each_disk_gib=.02,new_gpu_hours=0,cpu_core_hours_bound=4.1,new_disk_gib_bound=.08,
            basis='No ranking or source gathering: reuse retained1024-query arrays. Each tier evaluates252 per-query contrast features per readout with the previously executed family-bootstrap implementation.1200seconds per complete space/policy ladder includes loading, all tiers and a wide margin over completed primary paired-profile jobs.'),
        stopping='Any identity/monotonic/sentinel mismatch or ordinary resource/deadline limit leaves the affected ladder unresolved. Missing endpoint outputs gate only their dependent ladder. No weak-control fallback or cap increase.'))
    for ds,policies in tiers.items():
        for policy,roster in policies.items():
            enqueue(spec(f'19k-density-paired-{ds}-{policy}',MODULE+'.density_contrasts',['run',ds,policy],threads=2,memory=4,seconds=1200,disk=.02,
                outputs=[ROOT/'reports'/f'density-paired-{ds}-{policy}-v1.json'],card='U6',experiment='UC-U6-density-paired-v1',registration=REG,sources=sources),
                [dict(path=str(path(ds,n,w,policy,refs)),status='complete') for refs in roster for n,w in CELLS])


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
