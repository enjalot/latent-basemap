"""Measured quality/cost and inverse-budget views of the existing profile table."""
from .common import *
import csv
import math


def number(row,key):
    value=row.get(key,'')
    return float(value) if value not in ['',None,'None'] else math.nan


def label(row):
    return f"{int(row['training_rows'])/1e6:g}M / w{row['width']} / d{row['native_dimension']}"


def plots(rows):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':9,'svg.fonttype':'none'})
    figs=[];styles={}
    cells=sorted(set((r['training_rows'],r['width'],r['native_dimension']) for r in rows))
    for i,key in enumerate(cells):styles[key]=(plt.get_cmap('tab10')(i%10),'s' if key[2]=='16' else 'o')
    axes_specs=[('parameter_count',1e6,'Network parameters (millions)'),
                ('parent_fit_stage_seconds',3600,'Fit hours, including diagnostics'),
                ('warm_gpu_model_only_batch1_p95_seconds',.001,'Warm model-only batch1 p95 (ms)')]
    for metric in ['B15','B250']:
        fig,axes=plt.subplots(2,3,figsize=(13,7.5),constrained_layout=True)
        for axes_row,ds in zip(axes,['openalex','monet']):
            for ax,(xkey,scale,xlabel) in zip(axes_row,axes_specs):
                for r in rows:
                    if r['dataset']!=ds:continue
                    x=number(r,xkey)/scale;y=number(r,metric)*100
                    if not math.isfinite(x):continue
                    lo=number(r,metric+'_ci95_low')*100;hi=number(r,metric+'_ci95_high')*100
                    color,marker=styles[(r['training_rows'],r['width'],r['native_dimension'])]
                    ax.errorbar(x,y,yerr=[[max(0,y-lo)],[max(0,hi-y)]],color=color,marker=marker,linestyle='none',capsize=3,label=label(r))
                ax.set_xlabel(xlabel);ax.set_ylabel(f'{ds}: {metric} recovery (%)');ax.grid(alpha=.2)
                ax.margins(x=.15,y=.15)
            handles,labels=axes_row[0].get_legend_handles_labels()
            if handles:axes_row[0].legend(handles,labels,fontsize=7)
        fig.suptitle('Full common-horizon endpoints; clean1M references,4096 fixed dev queries\nConditional query-family intervals; latency excludes preprocessing, index/search and request overhead',fontsize=12)
        path=DOCS/'figures'/f'quality-cost-{metric}.svg';fig.savefig(path);plt.close(fig);figs.append(bind(path))
    fig,axes=plt.subplots(1,2,figsize=(13,5.6),constrained_layout=True)
    targets=[10,25,50,75,90]
    for ax,ds in zip(axes,['openalex','monet']):
        for r in rows:
            if r['dataset']!=ds:continue
            color,marker=styles[(r['training_rows'],r['width'],r['native_dimension'])]
            for q,style in [(50,'-'),(90,'--')]:
                y=[number(r,f'inverse_recovery{t}pct_query_p{q}') for t in targets]
                ax.plot(targets,y,color=color,marker=marker,linestyle=style,label=label(r) if q==50 else None,markersize=4)
        ax.set_yscale('log');ax.set_xlabel('Required source-neighbor recovery (%)');ax.set_ylabel('Required candidate budget');ax.set_title(ds)
        ax.set_xticks(targets);ax.grid(alpha=.2,which='both')
        handles,labels=ax.get_legend_handles_labels()
        if handles:ax.legend(handles,labels,fontsize=7)
    fig.suptitle('Inverse budgets on clean1M references: solid = query median, dashed = query90th percentile\nDiagnostic requirement grid, not product acceptance thresholds or end-to-end latency',fontsize=12)
    path=DOCS/'figures/inverse-budget-requirements.svg';fig.savefig(path);plt.close(fig);figs.append(bind(path))
    return figs


def refresh():
    table=DOCS/'capacity-table.csv'
    if not table.exists():return
    with table.open() as f:all_rows=list(csv.DictReader(f))
    rows=[r for r in all_rows if r['query_role']=='dev' and r['reference_policy']=='clean' and r['reference_rows']=='1000000' and r['updates']=='650874']
    rows=sorted(rows,key=lambda r:(r['dataset'],int(r['training_rows']),int(r['width']),int(r['native_dimension'])))
    if not rows:return
    signature=hashlib.sha256(json.dumps(rows,sort_keys=True).encode()).hexdigest()
    statep=ROOT/'cost-report-state.json';previous=read(statep) if statep.exists() else {}
    figures=previous.get('figures',[])
    if previous.get('signature')!=signature:figures=plots(rows)
    lines=['# Quality, model cost and candidate requirements','',f'Updated {now()}. [Campaign](README.md) · [All profiles and costs](capacity-table.csv) · [Plan coverage](plan-coverage.md) · [Density profiles](density-report.md)','',
        'These comparisons use completed650,874-update endpoints, the same4096 dev queries and clean1M references. Model-only inference time, training fit time, stored model bytes and candidate inspection budget are different costs. They are displayed separately; none is an end-to-end service measurement. All models and completed output dimensions are shown, without selecting a winner or imposing a product threshold.','',
        '| Space / support / model | Parameters | FP32 weights (MiB) | Serialized model (MiB) | Fit hours | Warm batch1 p95 (ms) | B15 (%) | B250 (%) | Median candidates for50% recovery | Query p90 candidates for90% recovery |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in rows:
        lines.append(f"| {r['dataset']} / {label(r)} | {int(r['parameter_count']):,} | {number(r,'weight_payload_fp32_bytes')/1024**2:.2f} | {number(r,'serialized_inference_model_bytes')/1024**2:.2f} | {number(r,'parent_fit_stage_seconds')/3600:.3f} | {number(r,'warm_gpu_model_only_batch1_p95_seconds')*1000:.4f} | {number(r,'B15')*100:.3f} | {number(r,'B250')*100:.3f} | {number(r,'inverse_recovery50pct_query_p50'):,.1f} | {number(r,'inverse_recovery90pct_query_p90'):,.1f} |")
    lines+=['','Fit time includes the fit\'s registered diagnostics but excludes separately charged graph/source preparation and downstream projection/scoring. The resource ledger reports complete GPU-stage occupancy and CPU charges. The weight payload excludes optimizer, preprocessing, activations and search/index state; serialized inference bytes are measured separately. Warm FP32 GPU timings include synchronization but exclude decoding/PCA, transfer, candidate search and request handling. Small timing differences are observations from this timing protocol, not a demonstrated service speedup.','',
        '![B15 quality versus model costs](figures/quality-cost-B15.svg)','![B250 quality versus model costs](figures/quality-cost-B250.svg)','',
        'The error bars are conditional query-family intervals for quality. They do not quantify timing, training-draw or fit-seed uncertainty. Native16D points, when complete, represent retrieval codes with additional coordinate/storage costs; they do not provide a2D display. The large-width Wshort probes are reported in the paired comparison and full CSV, and are excluded from these full-horizon figures.','',
        '![Inverse requirement curves](figures/inverse-budget-requirements.svg)','',
        'A low median required budget can coexist with a very large budget in the difficult-query tail. The full table retains10/25/50/75/90% recovery requirements, query quantiles and unreachable fractions. Missing values remain unmeasured; the lines connect the registered requirement grid without fitting a scaling law. Candidate counts are not converted into latency because a complete candidate-search and inspection service has not been measured.','',
        '**Validity:** identical query/reference roles and registered budgets; numerical qualification remains in the source profiles. **Mechanism:** capacity, dimension and support contrasts remain separate, with matched work and paired analyses. **Utility:** these observed operating points and tails support downstream requirements discussion. **Promotion:** not assessed; no application acceptance threshold or smallest universally sufficient model is claimed.','',
        'The next cost observation is a frozen end-to-end pipeline with preprocessing, actual index/search state, realistic query batches and any fallback. The current table cannot price omitted stages by treating them as zero.']
    path=DOCS/'quality-cost-report.md';path.write_text('\n'.join(lines)+'\n')
    write(statep,dict(updated_utc=now(),signature=signature,source_table=bind(table),figures=figures,report=bind(path)))
    evidence=read(DOCS/'evidence/manifest.json');evidence['quality_cost_views']=dict(report=bind(path),figures=figures)
    write(DOCS/'evidence/manifest.json',evidence)


if __name__=='__main__':refresh()
