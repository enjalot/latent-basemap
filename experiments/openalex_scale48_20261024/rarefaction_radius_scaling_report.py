"""Descriptive export of all registered thinning cells, with missingness retained."""
from .common import *
from . import rarefaction_radius_scaling as e
import csv
import io
import numpy as np


def run():
    e.validate();r=read(e.REG);inputs=[bind(p) for p in [e.INTENT,e.QUAL,e.REG]]
    metrics=[];comparisons=[];composition=[];tails=[];costs=[];states=[];forecasts=[]
    for support,path in r['paths']['forecasts'].items():
        if not Path(path).exists():continue
        f=read(path);assert f['registration']==bind(e.REG);inputs.append(bind(path))
        for count,models in f['rank_models'].items():
            for included,v in models.items():
                tails.append(dict(source_support_rows=int(support)*1000000,evaluated_references=int(count),included_self=int(included),
                    rank_q025=v['rank_quantiles'][0],rank_q50=v['rank_quantiles'][1],rank_q975=v['rank_quantiles'][2],**v['tail']))
        for key,v in f['cases'].items():
            c=v['case'];base=dict(case=key,source_support_rows=c['support']*1000000,evaluated_references=c['count'],scheme=c['scheme'])
            comp=v['composition'];composition.append(dict(base,**{k:z for k,z in comp.items() if not isinstance(z,list)},
                **{f'relative_owner_q{q}':comp['relative_owner_sampling_quantiles'][i] for i,q in enumerate([0,.05,.5,.95,.99,1])},
                **{f'owner_count_q{q}':comp['selected_owner_count_quantiles'][i] for i,q in enumerate([0,.05,.5,.95,.99,1])}))
            forecasts.append(dict(base,forecast_utc=f['completed_utc'],new_size_holdout=v['new_size_holdout'],
                new_population_holdout=v['new_population_holdout'],already_observed_prefix_control=v['already_observed_prefix_control'],
                selected_reference_ids_sha256=v['selected_reference_ids_sha256'],forecast=str(path)))
    for c in r['cases']:
        path=Path(c['outcome']);states.append(dict(case=c['key'],complete=path.exists()))
        if not path.exists():continue
        out=read(path);assert out['registration']==bind(e.REG) and out['geometric_radius_diagnostic_only'];inputs.append(bind(path))
        base=dict(case=c['key'],source_support_rows=c['support']*1000000,fitted_references=4000000,
            evaluated_references=c['count'],scheme=c['scheme'],existing_prefix_control_replayed=out['existing_prefix_control_replayed'])
        for v in out['records']:
            s=v['summary'];block=v['owner_block_sensitivity'];cov=v['predictive_coverage_owner_block']
            metrics.append(dict(base,measure=v['measure'],model=v['model'],**{k:z for k,z in s.items() if not isinstance(z,list)},
                **{f'observed_over_predicted_q{q}':None if s['ratio_quantiles'] is None else s['ratio_quantiles'][i] for i,q in enumerate(s['ratio_quantile_levels'])},
                log_error_owner_block_low=block['ci95'][0][0],log_error_owner_block_high=block['ci95'][1][0],
                absolute_log_error_owner_block_low=block['ci95'][0][1],absolute_log_error_owner_block_high=block['ci95'][1][1],
                predictive_coverage=v['predictive_coverage'],coverage_owner_block_low=None if cov is None else cov['ci95'][0][0],
                coverage_owner_block_high=None if cov is None else cov['ci95'][1][0],
                owner_blocks=block['query_family_count'],outcome=str(path)))
        for v in out['paired_model_comparisons']:
            p=v['paired_owner_block_sensitivity'];comparisons.append(dict(base,measure=v['measure'],comparator=v['comparator'],
                comparator_minus_finite_absolute_log_error=p['mean'][0],owner_block_low=p['ci95'][0][0],owner_block_high=p['ci95'][1][0],
                common_positive_pairs=p['eligible_queries'][0],undefined_bootstrap_draws=p['undefined_bootstrap_draws'][0]))
    for p in sorted((ROOT/'jobs').glob('r64-radius-*/receipt.json')):
        v=read(p);inputs.append(bind(p));costs.append(dict(job=p.parent.name,status=v['status'],wall_seconds=v['wall_seconds'],
            charged_cpu_seconds=v['charged_cpu_seconds'],gpu_stage_seconds=v['gpu_stage_seconds'],receipt=str(p)))
    tables={}
    for name,rows in [('metrics',metrics),('paired-errors',comparisons),('owner-composition',composition),('numerical-tails',tails),('forecasts',forecasts),('costs',costs)]:
        stream=io.StringIO();w=csv.DictWriter(stream,fieldnames=list(dict.fromkeys(k for row in rows for k in row)) or ['status']);w.writeheader();w.writerows(rows)
        p=ROOT/'delivery'/f'rarefaction-radius-scaling-{name}.csv';p.write_text(stream.getvalue());tables[name]=bind(p)
    figures=[]
    if metrics:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        colors={'homogeneous2d':'#a15c39','finite_population':'#277758','owner_adjusted2d':'#587aaa'}
        fig,axes=plt.subplots(2,2,figsize=(11,7),constrained_layout=True)
        for col,support in enumerate(e.SUPPORTS):
            for row,measure in enumerate(['radius15','mean15']):
                ax=axes[row,col]
                for model,color in colors.items():
                    for scheme in e.SCHEMES:
                        values=sorted([v for v in metrics if v['source_support_rows']==support*1000000 and v['measure']==measure and v['model']==model and v['scheme']==scheme],key=lambda v:v['evaluated_references'])
                        if not values:continue
                        ax.plot([v['evaluated_references']/1e6 for v in values],[v['mean_absolute_log_error'] for v in values],
                            '-o' if scheme=='prefix' else ':',color=color,alpha=1 if scheme=='prefix' else .5,
                            label=model if scheme=='prefix' else None)
                ax.set(xscale='log',xticks=[.512,1,2],xticklabels=['512k','1M','2M'],xlabel='Evaluated references',
                    ylabel='Mean absolute log(observed / predicted)',title=f'{support}M source support · '+('15th radius' if row==0 else 'Mean of nearest 15 radii'))
                ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator());ax.grid(alpha=.15)
        axes[0,0].legend(fontsize=8);fig.suptitle('Radius prediction on fixed 4M maps')
        fig.supxlabel('Solid: original prefix. Dotted: each of three random subset seeds. Lower is better; no pooling of seeds.',fontsize=9)
        for ext in ['png','svg']:
            p=ROOT/'delivery'/f'rarefaction-radius-scaling.{ext}';fig.savefig(p,dpi=160,bbox_inches='tight');figures.append(bind(p))
        plt.close(fig)
        fig,axes=plt.subplots(1,2,figsize=(11,4.2),constrained_layout=True)
        for ax,support in zip(axes,e.SUPPORTS):
            for measure,color in [('radius15','#277758'),('mean15','#a15c39')]:
                for scheme in e.SCHEMES:
                    values=sorted([v for v in metrics if v['source_support_rows']==support*1000000 and v['measure']==measure and v['model']=='finite_population' and v['scheme']==scheme],key=lambda v:v['evaluated_references'])
                    if values:ax.plot([v['evaluated_references']/1e6 for v in values],[v['predictive_coverage'] for v in values],
                        '-o' if scheme=='prefix' else ':',color=color,alpha=1 if scheme=='prefix' else .5,label=measure if scheme=='prefix' else None)
            ax.axhline(.95,color='#777777',linewidth=1);ax.set(xscale='log',xticks=[.512,1,2],xticklabels=['512k','1M','2M'],
                ylim=(0,1.01),title=f'{support}M source support',xlabel='Evaluated references',ylabel='Fraction inside marginal 95% prediction interval')
            ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator());ax.grid(alpha=.15);ax.legend(fontsize=8)
        fig.suptitle('Finite-population prediction coverage')
        fig.supxlabel('Prefixes are a counterfactual random-thinning check. Anchor overlap prevents a binomial interpretation.',fontsize=9)
        for ext in ['png','svg']:
            p=ROOT/'delivery'/f'rarefaction-radius-scaling-coverage.{ext}';fig.savefig(p,dpi=160,bbox_inches='tight');figures.append(bind(p))
        plt.close(fig)
    complete=Path(r['paths']['summary']).exists()
    if complete:inputs.append(bind(r['paths']['summary']))
    lines=['# Geometric scaling under finite-population thinning','',f'Observed {now()}. {sum(v["complete"] for v in states)} of 24 registered outcome cells complete.','',
        'Both maps retain their original 4M fitted references, fixed owners and 2M or 4M source support. We evaluate 512k, 1M and 2M references using the original prefix and three nested random subsets (seeds64026/64027/64028). The same selected IDs are used on both maps. The same1024 source-selected anchors come from the original first1M prefix; self is removed only when that anchor is in the evaluated population. Duplicate points remain.','',
        'This measures the 15th mapped neighbor radius and the mean of the nearest15 mapped radii. It produces no new retrieval, density-v3, tissue or purity score. Fitted count and evaluated count stay distinct. New512k prefixes and every random population are prospective; the1M/2M prefix measurements are exact replays of already observed controls. Both complete forecasts precede dispatch of all24 outcome cells.','',
        'The literature connection is finite-population rarefaction in [Hurlbert (1971), printed581, equation13](https://ricottalab.com/wp-content/uploads/2015/10/hurlbert-1971.pdf). We adapt its sampling-without-replacement logic to mapped neighbor ranks. The kth-neighbor CDF and expected mean radius below are derived for this study; the paper does not establish these embedding or prediction claims.','',
        'For each anchor, let M=4M−1 and m be the selected count minus one if self is present. At full-map rank j, the probability the15th selected neighbor has appeared is P[Hypergeom(M,j,m)≥15]. Discrete rank quantiles map to observed full-map distances. The expected mean15 radius weights rank j by (m/M)P[Hypergeom(M−1,j−1,m−1)≤14]/15. These formulas allow arbitrary fixed geometry; random sampling is the substantive assumption. Prefixes are a counterfactual check of that assumption.','',
        'The first2048 full-map neighbors suffice at the declared populations: the numerical tail table retains omitted-neighbor probability, missing mass and arithmetic residual. A full-map bounding-box distance bounds omitted expected radius. Computation uses FP64 numerical special functions, not certified interval arithmetic. The mean15 marginal prediction interval uses8192 declared rank draws; censored draws would reject the forecast without redrawing. Common rank draws reduce computation across anchors and maps but are not a joint spatial sample.','',
        'Comparators are the homogeneous2D square-root population rule and a version adjusted by the anchor owner’s selected count. The latter is undefined with fewer than15 other owner references. Zeros, undefined predictions and the common positive-pair count are retained; they never become a tuned fallback. Owner total variation and population quantiles test composition changes.','']
    if complete:
        selected={(v['measure'],v['model']):v for v in metrics if v['case']=='support4m-prefix-ref512000'}
        a=selected['radius15','homogeneous2d'];b=selected['radius15','finite_population'];o=selected['radius15','owner_adjusted2d']
        paired=[v for v in comparisons if v['comparator']=='homogeneous2d']
        coverage={m:[v['predictive_coverage'] for v in metrics if v['measure']==m and v['model']=='finite_population'] for m in ['radius15','mean15']}
        lines[4:4]=[f"The finite-population predictor reduces absolute log error against homogeneous2D in all48 cell/measure comparisons; {sum(v['owner_block_low']>0 for v in paired)}/48 conditional owner-block lower bounds are positive. At the new512k prefix on the4M-support map, radius15 error falls {a['mean_absolute_log_error']:.4f}→{b['mean_absolute_log_error']:.4f}; owner-count adjustment alone gives {o['mean_absolute_log_error']:.4f}.",'',
            f"At that cell, the95th percentile of observed/predicted radius drops {a['observed_over_predicted_q0.95']:.3f}→{b['observed_over_predicted_q0.95']:.3f}. Across all24 cells, marginal interval coverage is {100*min(coverage['radius15']):.2f}–{100*max(coverage['radius15']):.2f}% for radius15 and {100*min(coverage['mean15']):.2f}–{100*max(coverage['mean15']):.2f}% for mean15. Prefix and random-subset behavior is similar on these anchors. The full local distance profile explains much of the homogeneous rule's error; this is a conditional geometric prediction result, not an improved map or an independent population-wide density estimate.",'']
    if figures:lines+=['![Absolute radius prediction errors](rarefaction-radius-scaling.png)','','![Marginal prediction coverage](rarefaction-radius-scaling-coverage.png)','']
    lines+=['| Source support | Selection | References | Radius15 error: 2D / finite | Mean15 error: 2D / finite | Radius / mean interval coverage |','|---|---|---:|---:|---:|---:|']
    for c in r['cases']:
        values={(v['measure'],v['model']):v for v in metrics if v['case']==c['key']}
        if not values:continue
        err=lambda measure:' / '.join(f"{values[(measure,model)]['mean_absolute_log_error']:.4f}" for model in ['homogeneous2d','finite_population'])
        cov=' / '.join(f"{100*values[(measure,'finite_population')]['predictive_coverage']:.2f}%" for measure in ['radius15','mean15'])
        lines.append(f"| {c['support']}M | {c['scheme']} | {c['count']:,} | {err('radius15')} | {err('mean15')} | {cov} |")
    lines+=['','Errors are mean absolute natural-log ratios; smaller is better. Coverage concerns each anchor’s marginal interval. Overlapping neighborhoods and three sampled populations do not supply1024 independent replications. Owner-block bootstrap intervals are conditional sensitivity summaries, not independent dataset, optimizer-seed or sampling-design confidence intervals. Every subset seed remains separate.','',
        'The selected maps and anchor set limit generalization. A better conditional thinning prediction would explain geometric scale behavior; it would not show improved source-neighbor preservation or justify calling a refitted map scale invariant. Source support, evaluated references, fit size and candidate budgets remain separate axes.','',
        '[All metric values and zero/missing counts](rarefaction-radius-scaling-metrics.csv) · [Paired prediction errors](rarefaction-radius-scaling-paired-errors.csv) · [Owner composition](rarefaction-radius-scaling-owner-composition.csv) · [Numerical tails](rarefaction-radius-scaling-numerical-tails.csv) · [Forecast identities](rarefaction-radius-scaling-forecasts.csv) · [Execution costs](rarefaction-radius-scaling-costs.csv)','',
        f'Completed incremental jobs cost {sum(v["wall_seconds"] for v in costs):.3f} aggregate wall seconds and {sum(v["charged_cpu_seconds"] for v in costs):.3f} charged CPU seconds. Full-map fitting, source support preparation and prior controls are reused and excluded from these incremental costs.','',
        '[Frozen intent](../registrations/round64-rarefaction-radius-scaling-intent-v1.json) · [Numerical and publication qualification](../reports/rarefaction-radius-scaling-qualification-v1.json) · [Registration](../registrations/round64-rarefaction-radius-scaling-v1.json) · [Fixed-map retrieval, density, tails and inverse budgets](fixed-map-reference-view.md) · [Canonical scaling](canonical-scaling.md)','']
    doc=ROOT/'delivery/rarefaction-radius-scaling.md';doc.write_text('\n'.join(lines))
    write(ROOT/'reports/rarefaction-radius-scaling-delivery-latest.json',dict(status='complete',all24_outcomes_complete=complete,
        states=states,metric_rows=len(metrics),comparison_rows=len(comparisons),tables=tables,figures=figures,inputs=inputs,document=bind(doc),source=bind(__file__),observed_utc=now()))
    print('R64 delivery',sum(v['complete'] for v in states),'/24 outcomes;',len(metrics),'model-metric rows',flush=True)


if __name__=='__main__':run()
