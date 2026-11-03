"""Paired comparisons against both neural and strong-layout controls."""
from .common import *
from .readout import load_score,compare
from experiments.benchmark_20261019.review_development_reports import bootstrap
import numpy as np
import sys
import time
import csv


def run(tag):
    start=time.monotonic();regp=ROOT/'registrations'/f'{tag}-comparison-inputs-v1.json';reg=read(regp)
    families=np.load(ROOT/'data/legacy255k/query_families.i64.npy')
    controls={name:load_score(name) for name in reg['controls']}
    records=[]
    for name in reg['names']:
        s,a,b=load_score(name);fit=read(s['fit']['path']);p=read(fit['partition']['path'])
        comparisons={n:dict(score=controls[n][2],**compare(a,controls[n][1],families)) for n in controls}
        records.append(dict(name=name,score=b,fit=s['fit'],partition=fit['partition'],global_recall=a.mean(axis=0).tolist(),
            absolute_ci95=[bootstrap(a[:,j],families).tolist() for j in range(3)],comparisons=comparisons,
            zero_B15_fraction=float((a[:,0]==0).mean()),owner_recall=s['owner_recall'],
            source_coverage=p['query_reference_source15_coverage'],loaded_references=p['query_loaded_reference_count'],
            leaves=p['realized_leaves'],engine=fit.get('engine',fit.get('arm')),method=p['method']))
    values=np.array([r['global_recall'] for r in records])
    for i,r in enumerate(records):
        r['recall_pareto_front']=not any(np.all(other>=values[i]) and np.any(other>values[i]) for other in values)
    report=dict(status='complete',tag=tag,records=records,controls={n:v[2] for n,v in controls.items()},
        score_arithmetic_independently_recomputed=True,bootstrap='2000 family draws, fixed seed; pointwise exploratory intervals, not selection-adjusted',
        mode='full5000-query250000-reference transductive exposed development',registration=bind(regp),source=bind(Path(__file__)),
        elapsed_seconds=time.monotonic()-start,completed_utc=now())
    write(ROOT/'reports'/f'{tag}-comparisons-v1.json',report)
    with (ROOT/'delivery'/f'{tag}-comparisons.csv').open('w') as f:
        w=csv.writer(f);w.writerow(['case','leaves','B15_percent','B250_percent','B2000_percent','source_coverage_percent','mean_loaded_refs','B15_zero_query_percent'])
        for r in records:w.writerow([r['name'],r['leaves'],*[100*x for x in r['global_recall']],100*r['source_coverage']['mean'],r['loaded_references']['mean'],100*r['zero_B15_fraction']])
    print('PAIRED COMPARISONS',tag,len(records),time.monotonic()-start,flush=True)


if __name__=='__main__':run(*sys.argv[1:])
