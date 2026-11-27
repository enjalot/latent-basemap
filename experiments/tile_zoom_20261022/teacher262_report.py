"""Admission and readout of the single frozen coordinate replication."""
import sys
from .common import *
from .compare import comparison
from .project import parent_key

def gate():
    source=ROOT/'reports/coordinate-teacher-readout-v1.json';report=read(source);checks=[]
    for ds in ('openalex-denseon','monet-dino-pca768'):
        for arm in ('tile_only','ghost'):
            key=f'{ds}-65536-N2-teacher_{arm}-s42'
            r=next(r for r in report['parent_comparisons'] if r['candidate_key']==key and r['candidate_level']==3)
            b15,b250,broad=[r['budgets'][b] for b in ('B15','B250','B2000')]
            passed=((b15['difference']>=.005 and b15['ci95'][0]>0) or
                (b250['difference']>=.01 and b250['ci95'][0]>0)) and broad['difference']>=-.03
            checks.append(dict(model=key,passed=passed,comparison=r))
    assert all(c['passed'] for c in checks)
    write(ROOT/'reports/coordinate-teacher262-admission-v1.json',dict(status='passed',checks=checks,
        source=bind(source),registration=bind(ROOT/'registrations/coordinate-teacher262-v1.json'),completed_utc=now()))

def run():
    rows=[];contrasts=[];cost=[];leads=[];fitted=[]
    from .decision import retention
    for ds in ('openalex-denseon','monet-dino-pca768'):
        for arm in ('tile_only','ghost'):
            key=f'{ds}-262144-N2-teacher_{arm}-s42';fp=ROOT/'fits'/key/'fit_receipt.json';fit=read(fp)
            assert fit['binding']['train_rows']==262144 and fit['actual_updates']==8192
            assert fit['trainable_parameters']==1048576
            assert all(a['ownership_violations']==0 for role in fit['containment'].values() for a in role.values())
            cost.append(dict(key=key,fit=bind(fp),fit_seconds=fit['fit_seconds'],insertion=fit['insertion'],
                containment=fit['containment'],batch_independence=fit['insertion_batch_independence']))
            for z in (2,3):
                r=comparison(ds,262144,'heldout-262144',key,z,parent_key(ds,262144),0);rows.append(r)
                budget='B250' if z==2 else 'B15';threshold=.02 if z==2 else .01;b=r['budgets'][budget]
                checks=dict(benefit=b['difference']>=threshold and b['ci95'][0]>0,retention=retention(r))
                leads.append(dict(model=key,level=z,budget=budget,checks=checks,passes=all(checks.values()),
                    difference=b['difference'],ci95=b['ci95']))
                contrasts.append(comparison(ds,262144,'heldout-262144',key,z,f'{ds}-262144-N2-{arm}-s42',z))
                fitted.append(bind(ROOT/'scores'/key/f'z{z}/fitted-heldout-262144/summary.json'))
        for z in (2,3):contrasts.append(comparison(ds,262144,'heldout-262144',f'{ds}-262144-N2-teacher_ghost-s42',z,f'{ds}-262144-N2-teacher_tile_only-s42',z))
    write(ROOT/'reports/coordinate-teacher262-readout-v1.json',dict(status='complete',parent_comparisons=rows,
        mechanism_comparisons=contrasts,leads=leads,cost_and_qualification=cost,fitted_scores=fitted,
        scope='One seed, exposed development queries, fixed-owner coordinates plus costly frozen-training insertion; not a neural forward or a 2M validation. Independent coordinate parameter count scales with support.',
        registration=bind(ROOT/'registrations/coordinate-teacher262-v1.json'),completed_utc=now()))

if __name__=='__main__':
    if sys.argv[1]=='gate':gate()
    elif sys.argv[1]=='readout':run()
