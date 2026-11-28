"""One complete panel comparison, independently schedulable on CPU."""
import sys
from .common import *
from .compare import comparison
from .project import parent_key

def run(dataset,n,dimension,seed,panel):
    n,dimension,seed=int(n),int(dimension),int(seed)
    candidate=f'{dataset}-{n}-N{dimension}-ghost-s{seed}'
    control=f'{dataset}-{n}-N{dimension}-tile_only-s{seed}'
    parent=parent_key(dataset,n,dimension)
    rows=[]
    for level in (2,3):
        main=comparison(dataset,n,panel,candidate,level,control,level)
        benefit=main['budgets']['B15' if level==3 else 'B250']
        target=(.01 if n==262144 else .005) if level==3 else (.01 if n==65536 else .02)
        main['benefit_threshold']=target
        main['benefit_passed']=bool(benefit['difference']>=target and benefit['ci95'][0]>0)
        main['detail_retention_passed']=all(main['retention'][key] for key in (
            'b2000_lower_at_least_minus_3pp','supported_cohort_b250_lower_at_least_minus_3pp','zero_b250_upper_at_most_2pp'))
        rows.append(dict(level=level,candidate_vs_control=main,
            candidate_vs_parent=comparison(dataset,n,panel,candidate,level,parent,0),
            control_vs_parent=comparison(dataset,n,panel,control,level,parent,0)))
    output=ROOT/'comparisons'/f'{dataset}-{n}-N{dimension}-s{seed}'/f'{panel}.json'
    assert not output.exists()
    write(output,dict(status='complete',dataset=dataset,training_rows=n,dimensions=dimension,adapter_seed=seed,
        parent_seed=42,panel=panel,levels=rows,completed_utc=now(),
        study_scope='exposed development; fixed parent/grid; no sealed test or fresh confirmation'))
    print('comparison complete',dataset,n,dimension,seed,panel,
        [(r['level'],r['candidate_vs_control']['benefit_passed'],r['candidate_vs_control']['detail_retention_passed']) for r in rows])

if __name__=='__main__':run(*sys.argv[1:])
