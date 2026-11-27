"""Preserve parent and matched-METIS quality/loading comparisons at4M."""
from .common import *
from experiments.benchmark_20261019.review_development_reports import bootstrap
from experiments.tile_zoom_round2_20261022.sources import catalog
from experiments.openalex_windows_20261024.scale_readout import array
import numpy as np


def run():
    rp = ROOT/'registrations/round06-pagerank-best-basis-4m-v1.json'
    reg = read(rp)
    cp = ROOT/'reports/round06-pagerank-4m-parent-comparison-v1.json'
    comp = read(cp)
    assert comp['status'] == 'complete'
    parent = read(reg['parent']['path'])['name']
    method, panel = 'querygeometry_source15_r1', 'projection-4000000'
    def tile(name):
        return ROOT/'tile-scores'/name/method/panel/'summary.json'
    control = read(tile(parent))
    cc = array(control['arrays']['coverage'])
    groups = array(catalog()['openalex-denseon']['query_roles']['dev_queries']['groups'])
    records = []
    for row in comp['records']:
        arm = row['name']
        name = reg['names'][arm]
        tp = tile(name)
        t = read(tp)
        fit = read(ROOT/'fits'/name/'fit.json')
        assert t['status'] == 'complete' and fit['query_rows_in_selection'] == 0
        for key in ['query_ids_sha256', 'reference_ids_set_sha256', 'truth']:
            assert t['identity'][key] == control['identity'][key]
        delta = array(t['arrays']['coverage'])-cc
        ratio = t['loaded_references']['mean']/control['loaded_references']['mean']
        mp = ROOT/'reports'/('round06-pagerank-4m-vs-metis-'+arm+'-v1.json')
        comparison = read(mp)
        assert comparison['status'] == 'complete' and len(comparison['records']) == 1
        mt = read(tile(reg['matched_metis_names'][arm]))
        for key in ['query_ids_sha256', 'reference_ids_set_sha256', 'truth']:
            assert mt['identity'][key] == t['identity'][key]
        checks = dict(mean_loading_reduction_at_least_5pct=bool(ratio <= .95),
            global_B15_paired_lower_at_least_minus_002=bool(row['ci95'][0][0] >= -.002),
            global_B2000_paired_lower_at_least_minus_005=bool(row['ci95'][2][0] >= -.005),
            mean_tile_coverage_loss_at_most_02=bool(delta.mean() >= -.02))
        records.append(dict(arm=arm, name=name, global_comparison=row, tile_score=bind(tp),
            tile_means=t['means'], tile_zero_fraction=t['zero_fraction'], loaded_references=t['loaded_references'],
            mean_loading_ratio=ratio, coverage=t['source_neighbor_coverage'], coverage_difference=float(delta.mean()),
            coverage_difference_ci95=bootstrap(delta, groups).tolist(),
            leaves=read(fit['partition']['path'])['realized_leaves'], reference_tree_decision=fit['decision'],
            metis_comparison=bind(mp), metis_global_comparison=comparison['records'][0],
            loading_ratio_vs_metis=t['loaded_references']['mean']/mt['loaded_references']['mean'],
            coverage_difference_vs_metis=float(np.mean(array(t['arrays']['coverage'])-array(mt['arrays']['coverage']))),
            gate_checks=checks, advance_gate=all(checks.values())))
    write(ROOT/'reports/round06-pagerank-4m-gate-v1.json', dict(status='complete', registration=bind(rp),
        paired_parent_comparison=bind(cp), control_tile=bind(tile(parent)), records=records,
        interpretation='Same predeclared parent guardrails at4M,with every matched-METIS tradeoff retained. No change inloss budget,proposal capacity orquery rule. FFR anddensity remain separate outcomes evenwhen the parent gate passes.',
        source=bind(Path(__file__)), completed_utc=now()))


if __name__ == '__main__':
    run()
