"""Separate empirical quality, population, geometry and local-cost scaling."""
from .common import *
import csv
import io
import numpy as np


def cost_model(cells,model):
    owners=sorted({c['owner'] for c in cells})
    x=np.array([np.log(c['leaf_population']) for c in cells]);y=np.log([c['median_cpu_seconds'] for c in cells])
    groups=np.array([c['owner'] for c in cells])
    if model=='n_log_n':x=x+np.log(x)
    slope=1.
    if model=='power':
        xx=np.concatenate([x[groups==o]-x[groups==o].mean() for o in owners])
        yy=np.concatenate([y[groups==o]-y[groups==o].mean() for o in owners])
        slope=float(xx@yy/(xx@xx))
    intercepts={o:float(np.mean(y[groups==o]-slope*x[groups==o])) for o in owners}
    return slope,intercepts


def run():
    timing=ROOT/'reports/reference-cold-timing-v1.json';d=read(timing)
    assert d['status']=='complete' and d['all_originals_replayed_bitwise']
    cells=d['analysis']['cells'];full_slope,_=cost_model(cells,'power')
    np.testing.assert_allclose(full_slope,d['analysis']['within_owner_cpu_power_exponent'],atol=1e-12,rtol=0)
    train=[c for c in cells if c['reference_count']<8000000];test=[c for c in cells if c['reference_count']==8000000]
    assert len(train)==15 and len(test)==5
    rows=[];summaries=[]
    for model in ['n','n_log_n','power']:
        slope,intercepts=cost_model(train,model);errors=[]
        for c in test:
            x=np.log(c['leaf_population'])
            if model=='n_log_n':x+=np.log(x)
            predicted=float(np.exp(intercepts[c['owner']]+slope*x));actual=c['median_cpu_seconds'];error=actual/predicted-1
            rows.append(dict(model=model,owner=c['owner'],leaf_population=c['leaf_population'],reference_count=c['reference_count'],
                cpu_seconds_observed=actual,cpu_seconds_predicted=predicted,observed_over_predicted=actual/predicted,
                relative_prediction_error=(predicted-actual)/actual,trained_exponent=slope,
                interpretation='Retrospective scale holdout; all timings were previously observed.'))
            errors.append(abs(predicted-actual)/actual)
        summaries.append(dict(model=model,train_cells=15,evaluation_cells=5,exponent=slope,mean_absolute_relative_error=float(np.mean(errors)),maximum_absolute_relative_error=float(np.max(errors))))
    cp=ROOT/'delivery/local-layout-cost-scale-check.csv';stream=io.StringIO();w=csv.DictWriter(stream,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows);cp.write_text(stream.getvalue())
    shrink=2**(1-full_slope);double=2**full_slope
    lines=['# Which scaling relationships survived the larger maps?','',
        'Training support, fitted references, evaluated references, tile capacity, dimension and optimization exposure change different parts of the problem. This synthesis keeps their evidence separate. Quality forecasts retain their original timing labels; the cost check below is a new retrospective analysis of already observed timings.','',
        '**Quality versus canonical training support.** All 26 paired 2M-to-4M comparisons are complete on the same 1M heldout reference populations. Twenty-four conditions have the earlier 512K point; two OpenAlex 3D conditions have only 2M/4M. Among the 22 conditions prospective for all four forecast families, B15 mean absolute error is 1.005 pp for linear-log growth, 1.081 pp for power growth, 1.074 pp for bounded odds, and 0.790 pp for no change. That roster does not support choosing a single growth law for B15. At FFR1%, the corresponding errors are 4.214, 4.276, 4.221 and 4.669 pp: the ranking of forecast families changes with the metric. [Frozen models and every error](canonical-2m-to-4m-tradeoffs.md).','',
        'The canonical recipes have approximately constant positive work per point across 2M/4M, rather than constant total compute. Fixed epochs also leave other effective settings population-dependent. A causal data-size law would need matched compute, convergence and initialization controls; these benchmark comparisons do not supply them. [Recipe and exposure audit](canonical-recipe-comparison.md), [effective defaults](benchmark-effective-defaults.md).','',
        '**Quality versus refitted reference count.** The original 2M-coarse teacher and owner hierarchy are fixed while reference positions are refitted at nested 1M/2M/4M/8M projection prefixes. Selective query search reaches 31.3216% B15 at 8M. Its 4M-to-8M B15 change is −0.2816 pp with an interval spanning zero, while FFR1% rises by 1.7025 pp. The frozen power forecast overpredicts the latter by 1.4238 pp. These results support useful local recall at 8M; they do not support the same extrapolator for all budgets. [Nested reference ladder](query-racing-reference-ladder.md).','',
        '**Quality versus evaluated reference count.** Restricting the searched reference set in one unchanged 4M map changes both candidates and exact source neighbors. The actual-4M-support halving method gives B15 24.007%, 26.499%, 32.244% at 1M/2M/4M evaluated references. That curve differs from rebuilding three maps. FFR also increases its absolute candidate allowance with population. [Fixed-map study](fixed-map-reference-view.md).','',
        '**Local layout cost versus points per leaf.** The controlled replay uses five owners selected by their original population ranks, four reference scales, two repetitions, two concurrent single-thread workers, and the same 1,000-update cold solver. All 40 results reproduce original coordinates bitwise. It excludes input loading, import/warmup, packing and query placement. Concurrent machine activity remains recorded.','',
        '![Local layout cost scaling](reference-layout-timing.png)','',
        f'The within-owner power fit over all 20 median timings is **t ∝ n^{full_slope:.3f}**. Per-owner exponents range from 1.183 to 1.369. The saved owner-resampling interval is descriptive because these five purposively selected owners are not a random population sample. Neither the exponent nor its interval establishes asymptotic complexity.','',
        'A retrospective scale check fits only the 1M/2M/4M cells and predicts the existing 8M timing for each of the same five owners. Each model has an owner intercept; the power model also estimates one shared slope. Errors below are relative to measured CPU time. This was specified after all timings were known, so it is not a prospective validation.','',
        '| Cost model | Exponent when applicable | Mean absolute relative error at 8M | Maximum error |','|---|---:|---:|---:|']
    for s in summaries:lines.append(f"| {s['model']} | {s['exponent']:.4f} | {100*s['mean_absolute_relative_error']:.2f}% | {100*s['maximum_absolute_relative_error']:.2f}% |")
    lines+=['',
        f'Under the additional assumptions of balanced leaves and an unchanged per-leaf constant, t = c n^p implies total solver work C = c N^p L^(1−p), where N is total points and L is leaf count. The fitted p predicts {double:.2f}× work when N doubles at fixed L, or {shrink:.3f}× work when L doubles at fixed N (about {100*(1-shrink):.1f}% less). These are model-derived scenarios, not observed split-layout speedups. More boundaries can reduce source-neighbor coverage, and routing/preparation costs are excluded.','',
        'The useful next test is therefore a coverage-constrained split: keep original root ownership fixed, compare matched leaf populations and actual request/payload budgets, and only subdivide when the children preserve enough local neighbors. Measure the resulting query tail as well as average recall. A uniform rescaling of coordinates cannot improve rank-based recall; the useful change must come from relative layout, ownership resolution or routing.','',
        '**Density under reference thinning.** On unchanged 4M maps, the measured full local source-neighbor profile predicts thinning radii much better than homogeneous 2D scaling. The registered check covers 24 cells from two support sizes, three smaller populations and prefix/three random nested subsets. All 48 cell-by-radius comparisons favor the local profile under their conditional owner-block intervals. For actual4M support at512K references, R15 mean absolute log error falls from0.67965 to0.14747; the95th-percentile observed/predicted ratio falls from7.180 to1.360. The empirical prediction intervals describe this fixed map and sampling mechanism, not universal guarantees. [Prospective radius checks](rarefaction-radius-scaling.md).','',
        '**Dimension and optimization exposure need separate controls.** The fitted 3D experiment improves local recall but fails its broader-FFR transfer guard. Fixed512-update tile adaptation supplies progressively fewer updates per point as tiles grow. These failures remain in the record rather than being absorbed into a favorable support-size slope. [Voxel comparison](query-voxel.md), [tile updates](tile-update-tradeoffs.md).','',
        '[All local timing predictions](local-layout-cost-scale-check.csv) · [Original timing measurements](reference-layout-timing.csv) · [Campaign decisions](campaign-handoff.md) · [Metric definitions](metric-card.md)','']
    doc=ROOT/'delivery/scaling-law-synthesis.md';doc.write_text('\n'.join(lines))
    write(ROOT/'reports/scaling-law-synthesis-latest.json',dict(status='complete',source=bind(__file__),timing=bind(timing),
        full_range_exponent=full_slope,retrospective_scale_holdout=summaries,per_owner_predictions=rows,
        derived_scenarios=dict(double_population_fixed_leaves=double,double_leaves_fixed_population=shrink),
        new_layout_fits=False,new_numerical_outcomes_opened=False,document=bind(doc),csv=bind(cp),observed_utc=now()))
    print('Local cost retrospective checks:',summaries,flush=True)


if __name__=='__main__':run()
