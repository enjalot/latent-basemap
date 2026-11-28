"""Paired six-budget arithmetic, identity-family intervals and cohort tails."""
from .common import *
from experiments.openalex_windows_20261024.scale_readout import load,array
from experiments.tile_zoom_round2_20261022.sources import catalog
from experiments.benchmark_20261019.review_development_reports import bootstrap
import numpy as np
import sys


def run(registration):
    rp=Path(registration);reg=read(rp);c=catalog()['openalex-denseon']
    groups=array(c['query_roles']['dev_queries']['groups'])
    cohorts={field:array(rec['labels']).astype(str) for field,rec in c['cohorts'].items() if field!='year_raw'}
    cs,ca=load(reg['control']);records=[]
    for name,path in reg['candidates'].items():
        s,a=load(path)
        for key in ['truth','query_ids_sha256','reference_ids_set_sha256']:assert s['identity'][key]==cs['identity'][key]
        np.testing.assert_array_equal(a['budget_labels'],ca['budget_labels'])
        delta=a['recall']-ca['recall'];cis=[bootstrap(delta[:,j],groups).tolist() for j in range(6)]
        tails=[]
        for field,values in cohorts.items():
            for v in np.unique(values):
                mask=values==v;ng=len(np.unique(groups[mask]));r=dict(field=field,value=str(v),queries=int(mask.sum()),families=ng,
                    differences=delta[mask].mean(axis=0).tolist(),supported=ng>=30)
                if ng>=30:r['B15_ci95']=bootstrap(delta[mask,0],groups[mask]).tolist();r['B2000_ci95']=bootstrap(delta[mask,2],groups[mask]).tolist()
                tails.append(r)
        zero=(a['recall'][:,0]==0).astype(float)-(ca['recall'][:,0]==0).astype(float)
        records.append(dict(name=name,score=bind(path),means=a['recall'].mean(axis=0).tolist(),
            differences=delta.mean(axis=0).tolist(),ci95=cis,zero_fraction=(a['recall']==0).mean(axis=0).tolist(),
            zero_B15_difference=float(zero.mean()),zero_B15_ci95=bootstrap(zero,groups).tolist(),
            quantiles=np.quantile(a['recall'],[.05,.5,.95],axis=0).tolist(),cohorts=tails,
            selection_gate=bool(cis[0][0]>0 and cis[2][0]>=-.005)))
    write(reg['output'],dict(status='complete',control=bind(reg['control']),records=records,
        budget_labels=ca['budget_labels'].tolist(),all_six_budget_arithmetic_recomputed=True,
        condition='Frozen training support; public queries and heldout references independently inserted.',registration=bind(rp),
        bootstrap='2000 identity-family draws, fixed seed; exploratory pointwise intervals, no selection adjustment.',
        source=bind(Path(__file__)),completed_utc=now()))


if __name__=='__main__':run(*sys.argv[1:])
