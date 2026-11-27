"""Prespecified paired comparisons, isolated factorial contrasts and promotions."""
from .common import *
from .compare import comparison,score,bound_array
from .project import parent_key
from .sources import catalog
from experiments.benchmark_20261019.review_development_reports import bootstrap
import numpy as np
import sys


def key(ds,n,variant,seed=42):return f'{ds}-{n}-N2-r2_{variant}-s{seed}'

def retained(c):
    names=('b2000_lower_at_least_minus_3pp','supported_cohort_b250_lower_at_least_minus_3pp','zero_b250_upper_at_most_2pp')
    return all(c['retention'][name] for name in names)

def benefit(c,threshold):
    b=c['budgets']['B15'];return b['difference']>=threshold and b['ci95'][0]>0


def large(ds):
    comparisons=[];by={};parent=parent_key(ds,2000000)
    for panel in ('projection-8000000','mixed-10000000','heldout-1000000'):
        by[panel]={}
        for label,a,b,bz in [('insertion',key(ds,2000000,'parentinsertion'),parent,0),
            ('learning',key(ds,2000000,'uniform3'),key(ds,2000000,'parentinsertion'),3),
            ('total',key(ds,2000000,'uniform3'),parent,0)]:
            c=comparison(ds,2000000,panel,a,3,b,bz);c['contrast']=label
            comparisons.append(c);by[panel][label]=c
    p8=by['projection-8000000'];p10=by['mixed-10000000']
    decisions={}
    for contrast in ('insertion','learning','total'):
        decisions[contrast]=dict(primary_b15_threshold=.005,primary_benefit_passed=benefit(p8[contrast],.005),
            retention_8m=retained(p8[contrast]),retention_10m=retained(p10[contrast]))
        decisions[contrast]['passed']=all(decisions[contrast][k] for k in ('primary_benefit_passed','retention_8m','retention_10m'))
    write(ROOT/'reports'/f'large-{ds}-v1.json',dict(status='complete',dataset=ds,comparisons=comparisons,decisions=decisions,
        primary='8M unseen;10M retention;fixed1M regression',completed_utc=now(),protected_test_roles_opened=False))
    print('Large decisions',ds,decisions,flush=True)


def hierarchy(ds):
    dose=read(ROOT/'reports/insertion-dose-readout-v1.json')['selected_steps']
    prior=key(ds,262144,f'learned_t{dose}');uniform=key(ds,262144,'uniform3');parent=parent_key(ds,262144)
    comparisons=[];promotions=[];diagnostics=[]
    for variant,z in [('uniform3',3),('uniform4',4),('uniform5',5),('adaptive',6)]:
        model=key(ds,262144,variant);local={}
        for label,control,cz in [('prior_fine',prior,3),('matched_uniform3',uniform,3),('parent',parent,0)]:
            if control==model:continue
            c=comparison(ds,262144,'heldout-262144',model,z,control,cz);c['contrast']=label
            comparisons.append(c);local[label]=c
        eligible=variant!='uniform3' and benefit(local['prior_fine'],.01) and retained(local['prior_fine'])
        # The registered current-fine gate is retained. Matched-dose uniform3
        # is also reported to distinguish partition gains from training effects.
        promotions.append(dict(variant=variant,passed_registered_gate=bool(eligible),
            gain_over_prior_fine=local['prior_fine']['budgets']['B15']['difference'],
            matched_uniform3_b15=local.get('matched_uniform3',{}).get('budgets',{}).get('B15')))
        f=read(ROOT/'fits'/model/'fit_receipt.json');t=read(f['training_receipt']['path']);g=read(t['geometry']['path'])
        diagnostics.append(dict(model=model,level=z,geometry=t['geometry'],occupied_cells=t['sampler']['cells'],
            occupancy_quantiles=t['sampler']['occupancy_quantiles'],tree=g['tree'],
            retained_graph_affinity=t['sampler']['retained_source_affinity_fraction'],
            insertion=f['insertion'],containment=f['containment'],trainable_parameters=f['trainable_parameters'],actual_updates=f['actual_updates']))
    passing=[p for p in promotions if p['passed_registered_gate']]
    best=max(passing,key=lambda x:(x['gain_over_prior_fine'],x['variant']))['variant'] if passing else None
    write(ROOT/'reports'/f'hierarchy-{ds}-v1.json',dict(status='complete',dataset=ds,comparisons=comparisons,
        promotions=promotions,best_passing_variant=best,diagnostics=diagnostics,completed_utc=now(),protected_test_roles_opened=False))
    print('Hierarchy decision',ds,best,flush=True)


def boundary(ds):
    variants=['boundary_local_local','boundary_local_mixed','boundary_global_local','boundary_global_mixed']
    arrays={};bindings={};parents=[];simple=[]
    for v in variants:
        k=key(ds,262144,v);p,s,a,selected=score(k,3,'heldout-262144');arrays[v]=a;bindings[v]=bind(p)
        parents.append(comparison(ds,262144,'heldout-262144',k,3,parent_key(ds,262144),0))
    groups=bound_array(catalog()[ds]['query_roles']['dev_queries']['groups'])[selected]
    weights={
        'positive_main':[-.5,-.5,.5,.5],
        'global_negative_main':[-.5,.5,-.5,.5],
        'interaction':[1.,-1.,-1.,1.]}
    contrasts=[]
    for label,coeff in weights.items():
        delta=sum(c*arrays[v]['recall'] for c,v in zip(coeff,variants));budgets={}
        for j,b in enumerate(arrays[variants[0]]['budget_labels']):
            budgets[str(b)]=dict(difference=float(delta[:,j].mean()),ci95=list(map(float,bootstrap(delta[:,j],groups))))
        contrasts.append(dict(contrast=label,coefficients=dict(zip(variants,coeff)),scores=bindings,budgets=budgets,
            family_count=len(np.unique(groups)),query_count=len(groups)))
    for a,b in [(variants[2],variants[0]),(variants[3],variants[1]),(variants[1],variants[0]),(variants[3],variants[2])]:
        simple.append(comparison(ds,262144,'heldout-262144',key(ds,262144,a),3,key(ds,262144,b),3))
    write(ROOT/'reports'/f'boundary-{ds}-v1.json',dict(status='complete',dataset=ds,parent_comparisons=parents,
        simple_effects=simple,factorial_contrasts=contrasts,weight_totals_per_update=[1638,14746],
        insertion_same_across_fits=True,completed_utc=now(),protected_test_roles_opened=False))
    print('Boundary readout complete',ds,flush=True)

if __name__=='__main__':globals()[sys.argv[1]](sys.argv[2])
