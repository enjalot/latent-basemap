from .common import *
from experiments.benchmark_20261019.review_development_reports import bootstrap
from experiments.tile_zoom_round2_20261022.sources import catalog
from experiments.openalex_windows_20261024.scale_readout import array
import numpy as np


def run():
    rp=ROOT/'registrations/round06-pagerank-best-basis-v1.json';r=read(rp)
    cp=ROOT/'reports/round06-pagerank-parent-comparison-v1.json';comp=read(cp)
    parent=read(r['parent']['path'])['name'];method='querygeometry_source15_r1';panel='heldout-1000000'
    path=lambda name:ROOT/'tile-scores'/name/method/panel/'summary.json'
    control=read(path(parent));cc=array(control['arrays']['coverage'])
    groups=array(catalog()['openalex-denseon']['query_roles']['dev_queries']['groups']);records=[]
    for row in comp['records']:
        arm=row['name'];name=r['names'][arm];tile=read(path(name));fit=read(ROOT/'fits'/name/'fit.json')
        assert tile['status']=='complete' and fit['query_rows_in_selection']==0
        for key in ['query_ids_sha256','reference_ids_set_sha256','truth']:assert tile['identity'][key]==control['identity'][key]
        coverage=array(tile['arrays']['coverage']);delta=coverage-cc;ratio=tile['loaded_references']['mean']/control['loaded_references']['mean']
        mp=ROOT/'reports'/('round06-pagerank-vs-metis-'+arm+'-v1.json');metis=read(mp)['records'][0]
        mt=read(path(r['matched_metis_names'][arm]))
        checks=dict(mean_loading_reduction_at_least_5pct=bool(ratio<=.95),
            global_B15_paired_lower_at_least_minus_002=bool(row['ci95'][0][0]>=-.002),
            global_B2000_paired_lower_at_least_minus_005=bool(row['ci95'][2][0]>=-.005),
            mean_tile_coverage_loss_at_most_02=bool(delta.mean()>=-.02))
        records.append(dict(arm=arm,name=name,global_comparison=row,matched_metis_comparison=bind(mp),
            metis_differences=metis['differences'],metis_ci95=metis['ci95'],
            mean_loading_ratio_to_metis=tile['loaded_references']['mean']/mt['loaded_references']['mean'],
            tile_score=bind(path(name)),tile_means=tile['means'],tile_zero_fraction=tile['zero_fraction'],
            loaded_references=tile['loaded_references'],mean_loading_ratio=ratio,
            coverage=tile['source_neighbor_coverage'],coverage_difference=float(delta.mean()),
            coverage_difference_ci95=bootstrap(delta,groups).tolist(),
            leaves=read(fit['partition']['path'])['realized_leaves'],reference_tree_decision=fit['decision'],
            gate_checks=checks,advance_gate=all(checks.values())))
    write(ROOT/'reports/round06-pagerank-gate-v1.json',dict(status='complete',registration=bind(rp),
        paired_comparison=bind(cp),control_tile=bind(path(parent)),records=records,
        gate_note='Same parent-relative loading,coverage andpaired recall thresholds as Round3. Matched-budget METIS comparisons are descriptive;no threshold is selected from these outcomes.',
        source=bind(Path(__file__)),completed_utc=now()))


if __name__=='__main__':run()
