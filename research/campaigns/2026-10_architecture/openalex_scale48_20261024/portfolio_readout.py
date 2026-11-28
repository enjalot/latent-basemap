"""Separate source-proxy portfolio gains from independent-query transfer."""
from .common import *
from experiments.benchmark_20261019.review_development_reports import bootstrap
import numpy as np


def run():
    rp=ROOT/'registrations/round07-source-portfolio-v1.json';reg=read(rp)
    ep=ROOT/'registrations/round07-portfolio-evaluation-v1.json';evaluation=read(ep)
    parent=read(reg['parent']['path'])['name'];method='querygeometry_source15_r1';panel='heldout-1000000'
    group_binding=read(ROOT/'registrations/public-dev-metadata-v1.json')['datasets']['openalex-denseon']['groups']
    assert bind(group_binding['path'])==group_binding;groups=np.load(group_binding['path'])
    def tile(name):
        p=ROOT/'tile-scores'/name/method/panel/'summary.json';d=read(p);assert d['status']=='complete'
        arrays={}
        for key in ['eligible_reference_count','coverage']:
            b=d['arrays'][key];assert bind(b['path'])==b;arrays[key]=np.load(b['path'])
        np.testing.assert_allclose(arrays['eligible_reference_count'].mean(),d['loaded_references']['mean'],rtol=0,atol=1e-12)
        return p,d,arrays
    pp,p,pa=tile(parent);pc=ROOT/'reports/round07-portfolio-parent-comparison-v1.json';parent_comp=read(pc)
    records=[]
    for arm in evaluation['eligible_arms']:
        name=reg['names'][arm];tp,t,ta=tile(name)
        global_parent=next(x for x in parent_comp['records'] if x['name']==arm)
        summaries={};controls={}
        for family in ['metis','pagerank']:
            fp,f,fa=tile(evaluation[family+'_names'][arm]);controls[family]=(fp,f,fa)
            cp=ROOT/'reports'/f'round07-portfolio-vs-{family}-{arm}-v1.json';c=read(cp)
            delta_load=ta['eligible_reference_count']-fa['eligible_reference_count'];delta_coverage=ta['coverage']-fa['coverage']
            summaries[family]=dict(tile_report=bind(fp),comparison=bind(cp),
                global_comparison=next(x for x in c['records'] if x['name']==arm),
                mean_loading_ratio=t['loaded_references']['mean']/f['loaded_references']['mean'],
                mean_loading_difference=float(delta_load.mean()),mean_loading_difference_ci95=bootstrap(delta_load,groups).tolist(),
                mean_coverage_difference=float(delta_coverage.mean()),mean_coverage_difference_ci95=bootstrap(delta_coverage,groups).tolist())
        ratio=t['loaded_references']['mean']/p['loaded_references']['mean']
        coverage=t['source_neighbor_coverage']['mean']-p['source_neighbor_coverage']['mean']
        parent_gate=bool(ratio<=.95 and coverage>=-.02 and global_parent['ci95'][0][0]>=-.002 and global_parent['ci95'][2][0]>=-.005)
        family=min(controls,key=lambda k:(controls[k][1]['loaded_references']['mean'],k));matched=summaries[family]
        g=matched['global_comparison']
        transfer=bool(parent_gate and matched['mean_loading_ratio']<=.99 and matched['mean_coverage_difference']>=-.02
                      and g['ci95'][0][0]>=-.002 and g['ci95'][2][0]>=-.005)
        fit=read(ROOT/'fits'/name/'fit.json')
        records.append(dict(arm=arm,leaves=read(fit['partition']['path'])['realized_leaves'],tile_report=bind(tp),
            mean_loading_ratio_to_parent=ratio,coverage_difference_from_parent=coverage,global_comparison_to_parent=global_parent,
            inherited_parent_gate=parent_gate,single_family_comparisons=summaries,
            best_single_family_by_mean_loading=family,additional_4m_transfer_gate=transfer))
    write(ROOT/'reports/round07-portfolio-gate-v1.json',dict(status='complete',registration=bind(rp),
        evaluation_registration=bind(ep),parent_comparison=bind(pc),parent_tile=bind(pp),records=records,
        uncertainty='Paired2000identity-family draws for recall,loading differences andcoverage differences. Exploratorypointwise intervals;no selection adjustment or dataset-level inference.',
        source=bind(Path(__file__)),completed_utc=now()))


if __name__=='__main__':
    run()
