"""Add matched historical/current budget curves to the qualified metric joins."""
from .common import *
from . import metric_inventory as original
from collections import Counter,defaultdict
import csv
import numpy as np


def run():
    qualification=ROOT/'reports/metric-inventory-qualification-v1.json';q=read(qualification)
    assert q['status']=='passed' and q['source']==bind(Path(original.__file__))
    profiles=defaultdict(list)
    for p in (ROOT/'reports/metric-profiles').glob('**/profile.json'):
        r=read(p);assert r['status']=='complete' and r['primary_six_budget_replay']
        assert bind(r['summary']['path'])==r['summary']
        profiles[(r['summary']['path'],r['summary']['sha256'])].append((p,r))
    densities,index=original.density_records();scores=original.score_records();rows=[]
    for rec in scores:
        candidates=profiles.get((rec['summary']['path'],rec['summary']['sha256']),[])
        rec['profile']=None
        for p,r in candidates:
            assert r['query_count']==rec['query_count']
            assert r['identity']['dataset']==rec['dataset']
            assert r['identity']['query_ids_sha256']==rec['query_ids_sha256']
            assert r['identity']['reference_ids_set_sha256']==rec['reference_ids_set_sha256']
            if rec['profile'] is not None:
                previous=rec['profile']
                np.testing.assert_allclose(previous['log_budget_mean_recall']['means'],r['log_budget_mean_recall']['means'],rtol=0,atol=1e-14)
                np.testing.assert_array_equal(previous['absolute_budget_curve']['budgets'],r['absolute_budget_curve']['budgets'])
                np.testing.assert_array_equal(previous['full_population_fraction_curve']['fractions'],r['full_population_fraction_curve']['fractions'])
            rec['profile']=r;rec['profile_report']=bind(p)
        whole,components=original.density_matches(rec['dataset'],rec['reference_coordinates'],rec['reference_count'],index)
        assert len(whole)<=1
        rec['whole_reference_density']=whole[0]['report'] if whole else None
        rec['component_density_reports']=[d['report'] for d in components]
        row=original.flatten(rec,whole[0] if whole else None)
        row['budget_profile_status']='available' if rec['profile'] else 'pending_or_unmeasured'
        if rec['profile']:
            p=rec['profile']['log_budget_mean_recall'];assert p['labels']==['absolute_B15_to_B2000','full_population_fraction_0.01pct_to_1pct']
            row.update(absolute_log_budget_mean_recall=p['means'][0],fraction_log_budget_mean_recall=p['means'][1],
                budget_profile_path=rec['profile_report']['path'])
        rows.append(row)
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ');out=ROOT/'reports/metric-inventories-v2'/(stamp+'.json')
    result=dict(status='complete',observed_utc=now(),scores=scores,densities=densities,
        score_population_counts=dict(Counter(r['family'] for r in rows)),
        coverage=dict(scores=len(scores),budget_profiles=sum(s['profile'] is not None for s in scores),density_maps=len(densities),
            whole_reference_density=sum(s['whole_reference_density'] is not None for s in scores),
            corrected_tissue_maps=sum(d['mass_corrected_tissue'] is not None for d in densities)),
        interpretation='Additive receipt aggregation withthe unchanged qualified dataset/path/hash/count density join. Budget profiles join only exactscorebindings andmatching query/reference identities. Duplicate adapters must agree. No cross-metric composite;emptyfields remain pending orunmeasured.',
        base_qualification=bind(qualification),base_core=bind(Path(original.__file__)),source=bind(Path(__file__)))
    immutable(out,result);cp=ROOT/'delivery/metric-comparison-v2-latest.csv'
    with cp.open('w',newline='') as f:
        columns=list(dict.fromkeys(k for row in rows for k in row));writer=csv.DictWriter(f,fieldnames=columns)
        writer.writeheader();writer.writerows(rows)
    write(ROOT/'reports/metric-inventory-v2-latest.json',dict(inventory=bind(out),comparison_csv=bind(cp),observed_utc=now()))
    print(json.dumps(dict(path=str(out),csv=str(cp),coverage=result['coverage'],populations=result['score_population_counts'])),flush=True)


if __name__=='__main__':run()
