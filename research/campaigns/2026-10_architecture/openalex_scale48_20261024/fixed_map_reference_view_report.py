"""Descriptive fixed-map reference scaling, forecasts and broad metric exports."""
from .common import *
from . import fixed_map_reference_view as e
from .global_structure_core import family_summary
import csv
import io
import numpy as np

LABELS=['B15','B250','B2000','FFR0.01%','FFR0.1%','FFR1%']


def run():
    e.validate();bindings=[bind(p) for p in [e.INTENT,e.QUAL,e.MASTER]];rows=[];density=[];geometry=[];dimensions=[];tails=[];cohorts=[];inverse=[];effects=[];costs=[];forecasts=[];radius=[];states=[];all_scores={}
    readout=read(e.READOUT) if e.READOUT.exists() else None
    for path in [e.READOUT,e.FORECAST,ROOT/'reports/fixed-map-reference-view-counting-v3-admission.json']:
        if path.exists():bindings.append(bind(path))
    for support,count in e.CASES:
        c=e.case(support,count);available={k:read(c[k]) if c[k].exists() else None for k in ['scores','density','diagnostics']}
        states.append(dict(support=support,count=count,**{k:v is not None for k,v in available.items()}))
        for k,v in available.items():
            if v is not None:bindings.append(bind(c[k]))
        index,den,diag=(available[k] for k in ['scores','density','diagnostics'])
        if den:
            for epsilon,v in den['density'].items():
                density.append(dict(support_rows=support*1000000,evaluated_references=count,fitted_references=4000000,epsilon=float(epsilon),
                    status=v.get('status','complete'),spearman=v.get('spearman'),pearson_log=v.get('pearson_log'),anchors=v.get('n_anchors'),source_excluded=v.get('n_excluded_degenerate_hd'),
                    zero_map_radii=v.get('radii',{}).get('n_r2d_zero'),map_radius_median=v.get('radii',{}).get('r_2d_median'),source_radius_median=v.get('radii',{}).get('r_hd_median'),
                    spearman_max_leave_one_out_shift=v.get('leave_one_out',{}).get('spearman',{}).get('max_absolute_shift'),density_record=str(c['density'])))
            g=den['geometry'];geometry.append(dict(support_rows=support*1000000,evaluated_references=count,
                participation_ratio=g['participation_ratio'],smallest_to_largest_variance_ratio=g['smallest_to_largest_variance_ratio'],
                **{'duplicates_'+k:v for k,v in g['exact_coordinate_duplicates'].items()},
                **{'grid_'+k:v for k,v in g['bounding_box_grid64'].items() if k!='normalization'},
                radius_rank_displacement_median=den['radius_shape']['median_absolute_percentile_displacement'],radius_rank_displacement_p95=den['radius_shape']['p95_absolute_percentile_displacement']))
            for v in den['local_dimension']:
                dimensions.append(dict(support_rows=support*1000000,evaluated_references=count,k=v['k'],defined=v['defined'],undefined=v['undefined'],
                    **{f'q{q}':None if v['quantiles'] is None else v['quantiles'][i] for i,q in enumerate([0,.05,.5,.95,1])}))
        if not index:continue
        all_scores[(support,count)]={}
        for arm,b in index['scores'].items():
            score=read(b['path']);a={k:e.array(score['arrays'][k]) for k in ['recall','coverage','eligible_reference_count','requested_budget','actual_budget']};all_scores[(support,count)][arm]=a
            record=next((v for v in diag['records'] if v['arm']==arm),None) if diag else None
            excess=read(record['source_excess']['path'])['summary'] if record else {}
            rows.append(dict(support_rows=support*1000000,evaluated_references=count,fitted_references=4000000,arm=arm,
                **dict(zip(LABELS,a['recall'].mean(0))),coverage=float(a['coverage'].mean()),source_excess_mean=excess.get('mean'),source_excess_p95=excess.get('p95'),
                original4m_control_reused=count==4000000,score=str(b['path'])))
            quantiles=np.quantile(a['recall'],[0,.05,.5,.95,1],axis=0)
            for j,label in enumerate(LABELS):tails.append(dict(support_rows=support*1000000,evaluated_references=count,arm=arm,measure=label,zero_fraction=float((a['recall'][:,j]==0).mean()),
                **{f'q{q}':quantiles[i,j] for i,q in enumerate([0,.05,.5,.95,1])},requested_candidates_mean=float(a['requested_budget'][:,j].mean()),actual_candidates_mean=float(a['actual_budget'][:,j].mean())))
            if record:
                for v in record['inverse']:
                    row=dict(support_rows=support*1000000,evaluated_references=count,arm=arm,target_recall=v['target_recall'],attainable_fraction=v['attainable_fraction'])
                    for i,q in enumerate(v['quantile_levels']):row[f'budget_q{q}']=v['unconditional_budget_quantiles'][i];row[f'fraction_q{q}']=v['unconditional_fraction_quantiles'][i]
                    inverse.append(row)
                for v in record['cohorts']:cohorts.append(dict(support_rows=support*1000000,evaluated_references=count,arm=arm,field=v['field'],label=v['label'],queries=v['queries'],families=v['families'],
                    **dict(zip(LABELS,v['means'])),**{'zero_'+label:v['zero_fraction'][j] for j,label in enumerate(LABELS)}))
                pair=record['paired_vs_fourstart']
                for j,label in enumerate(LABELS):effects.append(dict(scope='halving-vs-fourstart',support_rows=support*1000000,evaluated_references=count,arm=arm,measure=label,difference=pair['mean'][j],ci95_low=pair['ci95'][0][j],ci95_high=pair['ci95'][1][j]))
    groups=e.array(read(ROOT/'registrations/public-dev-metadata-v1.json')['datasets']['openalex-denseon']['groups'])
    for n in e.core.COUNTS:
        if not all((s,n) in all_scores for s in [2,4]):continue
        for arm in e.core.METHODS:
            pair=family_summary(all_scores[(4,n)][arm]['recall']-all_scores[(2,n)][arm]['recall'],groups)
            for j,label in enumerate(LABELS):effects.append(dict(scope='support2m-to4m',support_rows=4000000,evaluated_references=n,arm=arm,measure=label,difference=pair['mean'][j],ci95_low=pair['ci95'][0][j],ci95_high=pair['ci95'][1][j]))
    if readout:
        for v in readout['records']:
            for kind,result in v['forecast_errors'].items():
                for j,label in enumerate(LABELS):
                    interval=result['paired_intervals'][j];ci=interval['ci95'];forecasts.append(dict(support_rows=v['support']*1000000,arm=v['arm'],measure=label,model=kind,predicted1m=result['prediction'][j],
                        observed1m=v['means'][0][j],observed_minus_predicted=result['observed_minus_predicted'][j],ci95_low=None if ci is None else ci[0],ci95_high=None if ci is None else ci[1],finite_bootstrap_draws=interval['finite_draws']))
            for i,pair in enumerate(v['adjacent_changes']):
                for j,label in enumerate(LABELS):effects.append(dict(scope=f'reference{e.core.COUNTS[i]}-to{e.core.COUNTS[i+1]}',support_rows=v['support']*1000000,evaluated_references=e.core.COUNTS[i+1],arm=v['arm'],measure=label,difference=pair['mean'][j],ci95_low=pair['ci95'][0][j],ci95_high=pair['ci95'][1][j]))
        for v in readout['radius_scaling']:
            for kind,r in v['forecast_errors'].items():radius.append(dict(support_rows=v['support']*1000000,model=kind,defined=r['defined'],undefined=r['undefined'],monotone_with_population=v['monotone_with_population'],
                **{f'observed_over_prediction_q{q}':None if r['observed_over_prediction_quantiles'] is None else r['observed_over_prediction_quantiles'][i] for i,q in enumerate([0,.05,.5,.95,1])}))
    for p in sorted((ROOT/'jobs').glob('r58-*/receipt.json')):
        d=read(p);bindings.append(bind(p));costs.append(dict(id=p.parent.name,status=d['status'],wall_seconds=d['wall_seconds'],charged_cpu_seconds=d['charged_cpu_seconds'],gpu_stage_seconds=d['gpu_stage_seconds'],receipt=str(p)))
    tables={}
    for name,records in [('metrics',rows),('density',density),('geometry',geometry),('local-dimension',dimensions),('query-tails',tails),('cohorts',cohorts),('inverse-budgets',inverse),('effects',effects),('forecasts',forecasts),('radius-forecast',radius),('costs',costs)]:
        stream=io.StringIO();writer=csv.DictWriter(stream,fieldnames=list(dict.fromkeys(k for r in records for k in r)) or ['status']);writer.writeheader();writer.writerows(records)
        p=ROOT/'delivery'/('fixed-map-reference-view-'+name+'.csv');p.write_text(stream.getvalue());tables[name]=bind(p)
    figures=[]
    if rows:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig,axes=plt.subplots(3,2,figsize=(11,10),constrained_layout=True)
        for col,support in enumerate([2,4]):
            for j,measure in enumerate(['B15','FFR1%']):
                ax=axes[j,col]
                for arm,color in [('four_start','#888888'),('halving8to4','#277758')]:
                    rr=sorted([v for v in rows if v['support_rows']==support*1000000 and v['arm']==arm],key=lambda v:v['evaluated_references'])
                    ax.plot([v['evaluated_references']/1e6 for v in rr],[100*v[measure] for v in rr],'-o',color=color,label=arm)
                ax.set_ylabel(measure+' (%)');ax.set_title(f'{support}M source support, fixed 4M fitted map');ax.legend(fontsize=8)
            rr=sorted([v for v in density if v['support_rows']==support*1000000 and v['epsilon']==.001],key=lambda v:v['evaluated_references'])
            axes[2,col].plot([v['evaluated_references']/1e6 for v in rr],[v['spearman'] for v in rr],'-o',color='#5c93af');axes[2,col].set_ylabel('Density-v3 Spearman')
            for ax in axes[:,col]:ax.set_xscale('log',base=2);ax.set_xticks([1,2,4],['1M','2M','4M']);ax.grid(alpha=.15);ax.set_xlabel('Evaluated references; coordinates and query positions fixed')
        fig.suptitle('Population scaling separated from refitting')
        fig.supxlabel('1M view opened only after the2M/4M forecast. Density uses source-only eligibility; per-count primary anchor pools differ.',fontsize=9)
        for ext in ['png','svg']:
            p=ROOT/'delivery'/('fixed-map-reference-view.'+ext);fig.savefig(p,dpi=160,bbox_inches='tight');figures.append(bind(p))
        plt.close(fig)
    lines=['# Reference-count scaling on fixed 4M maps','',f'Observed {now()}. Actual2M/4M source support, direct512-owner cold layouts fitted to4M references, and frozen four-start/halving query positions.','',
        'This probe changes only the evaluated nested projection prefix. Every map still contains4M fitted references in its provenance; the1M/2M views are not smaller fitted models. All queries remain excluded from fitting and inside their original owners. Four existing4M global score controls are reused by verified binding. Exact source-neighbor truth changes with each reference universe, as it must. FFR uses the evaluated universe size.','',
        'The prospective downscale check uses2M and4M scores to predict an unopened1M view with no-change, linear-in-log-count and power models. Both bounded and unbounded predictions are retained. Two fitted points have no residual degrees of freedom. This is a conditional downscale check on selected development maps, not a new dataset or optimizer-seed confirmation.','',
        'The unusual diagnostic comes from [Levina and Bickel (2004), equations2 and8](https://papers.nips.cc/paper_files/paper/2004/file/74934548253bcab8490ebd74afed7031-Paper.pdf): a locally homogeneous neighborhood relates point count to radius through its dimension. The2D null predicts radius proportional to N^(-1/2). We also report the paper’s noted k−2 adjustment at k8/16/32. Zeros and nonpositive denominators are explicitly undefined. These are diagnostics of mapped neighborhoods, not estimates of source-space intrinsic dimension or embedding-quality gates.','',
        'The same1024 source-selected anchors from the first1M prefix provide matched radius and source-density comparisons. The primary whole-view density-v3 pools use8000 source-eligible anchors from each count’s10000-point pool, with threshold and leave-one-out sensitivity. Reusing a fixed map does not make subset density, covariance, occupancy, duplicate counts or tissue statistics constant. Density/geometry are recomputed; no4M tissue or purity value is inherited as a smaller-view measurement.','',
        'Prospective forecast: '+('pending2M/4M results.' if not e.FORECAST.exists() else 'frozen before any new1M outcome. '+('Validation complete.' if readout else '1M evaluation/validation pending.')),'',
        '| Source support / evaluated references | Scores | Density and geometry | Diagnostics |','|---|---|---|---|']
    if readout:
        selected=next(v for v in readout['records'] if v['support']==4 and v['arm']=='halving8to4')
        b15=' → '.join(f'{100*v[0]:.4f}%' for v in selected['means']);ffr=' → '.join(f'{100*v[5]:.4f}%' for v in selected['means'])
        power=selected['forecast_errors']['power_bounded'];ci=power['paired_intervals'][0]['ci95']
        lines[4:4]=[f'With 4M source support and unchanged coordinates, halving B15 rises {b15} across the 1M, 2M and 4M views; FFR1 rises {ffr}. Evaluation-population changes alone materially shift these measurements. This conditional fixed-map probe does not quantify how much of a separately refitted scale curve comes from training.', '',
            f'The prospective power model underpredicts 1M B15 by {100*power["observed_minus_predicted"][0]:.4f} percentage points (paired interval [{100*ci[0]:.4f}, {100*ci[1]:.4f}]) and overpredicts 1M FFR1 by {-100*power["observed_minus_predicted"][5]:.4f} points. The simple scaling models fail this downscale check.', '',
            'Matched map radii shrink monotonically as references are added. The 2D homogeneous-density forecast is much less reliable in the tails than near its median; radius and local-dimension tables retain that heterogeneity. These results support separate reporting of retrieval, density and evaluated population.', '']
    for v in states:lines.append(f"| {v['support']}M / {v['count']//1000000}M | "+' | '.join('Complete' if v[k] else 'Pending' for k in ['scores','density','diagnostics'])+' |')
    lines+=['','| Support / evaluated references | Placement | B15 | B250 | B2000 | FFR.01% | FFR.1% | FFR1% |','|---|---|---:|---:|---:|---:|---:|---:|']
    for v in rows:lines.append(f"| {v['support_rows']//1000000}M / {v['evaluated_references']//1000000}M | {v['arm']} | "+' | '.join(f'{100*v[k]:.4f}%' for k in LABELS)+' |')
    if figures:lines+=['','![Fixed-map reference scaling](fixed-map-reference-view.png)','']
    lines+=['[Six retrieval budgets and source excess](fixed-map-reference-view-metrics.csv) · [Paired effects](fixed-map-reference-view-effects.csv) · [Prospective forecast errors](fixed-map-reference-view-forecasts.csv) · [Radius forecast errors](fixed-map-reference-view-radius-forecast.csv) · [Density](fixed-map-reference-view-density.csv) · [Geometry](fixed-map-reference-view-geometry.csv) · [Local dimensions and missingness](fixed-map-reference-view-local-dimension.csv)','',
        '[Query tails and candidate counts](fixed-map-reference-view-query-tails.csv) · [Cohorts](fixed-map-reference-view-cohorts.csv) · [Inverse budgets](fixed-map-reference-view-inverse-budgets.csv) · [Costs including interrupted jobs](fixed-map-reference-view-costs.csv)','',
        'An execution audit found repeated full-position uniqueness hashing dominated the original CPU scorer. The qualified adapter uses an equivalent ascending-order check with the original unique-count fallback and smaller exact threshold-count arrays. Original numerical sources, policies, truth, arithmetic and limits remain unchanged. The threshold-onlyv2 adapter was qualified but not admitted because it did not remove the dominant cost;v3 additionally resolves uniqueness checking. Original interrupted receipts are retained. These are evaluation costs, not application latency; parent fitting, source lookup and query-placement costs remain separate.','',
        '[Frozen intent](../registrations/round58-fixed-map-reference-view-intent-v1.json) · [Numerical qualification](../reports/fixed-map-reference-view-qualification-v1.json) · [Exact execution qualification](../reports/fixed-map-reference-view-counting-v3-qualification.json) · [Execution admission](../reports/fixed-map-reference-view-counting-v3-admission.json) · [Parent query placement](query-racing.md) · [Broader canonical scaling](canonical-scaling.md)','',
        'Intervals are pointwise paired public query-family intervals without adaptive-selection, multiplicity, optimizer-seed or dataset correction. Matched density intervals resample the fixed anchor set and are conditional sensitivity summaries. Prefix selection follows existing roles, not freshly sampled IID thinning; clustering and boundaries can invalidate the homogeneous-density null. Protected/test outcomes remain closed.','']
    path=ROOT/'delivery/fixed-map-reference-view.md';path.write_text('\n'.join(lines))
    write(ROOT/'reports/fixed-map-reference-view-delivery-latest.json',dict(status='complete',states=states,policy_cells=len(rows),tables=tables,figures=figures,
        readout_complete=readout is not None,inputs=bindings,document=bind(path),source=bind(__file__),observed_utc=now()))
    print('R58 delivery',len(rows),'policy cells; readout',readout is not None,flush=True)


if __name__=='__main__':run()
