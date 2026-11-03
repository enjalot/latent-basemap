"""Separate cached allocation work, context work and repeated timing variation."""
from .common import *
from . import routing_kernel_cost as audit
import csv
import io
import numpy as np


def run():
    audit.validate();bindings=[bind(audit.INTENT),bind(audit.REG),bind(audit.QUAL)];cells=[];rows=[];matched=[];branch_rows=[];branch_counts=[]
    arrays={};positive={}
    for support,count in audit.priced.CASES:
        c=audit.case(support,count)
        if not c['output'].exists():continue
        d=read(c['output']);assert d['all_selected_unions_equal_frozen_production'] and d['protocol']==bind(audit.REG)
        bindings.append(bind(c['output']));cells.append(d)
        a=np.load(d['arrays']['path']);assert bind(d['arrays']['path'])==d['arrays']
        arrays[(support,count)]={k:a[k] for k in a.files}
        route=read(c['routes']);index=read(c['source_index']);load=audit.priced.inputs.array
        remaining=load(route['solver']['priced_fine075']['remaining_payload'])
        original_population=np.bincount(load(index['arrays']['cell_owner']),weights=load(index['arrays']['populations'])).astype(np.int64)
        owners=load(route['inputs']['owner'])[count:]
        np.testing.assert_array_equal(remaining,load(route['arms']['bulk12_replay']['loaded_references'])-original_population[owners])
        assert (remaining>=0).all()
        positive[(support,count)]=remaining[a['rows']]>0
        branch_counts.append(dict(support_rows=support*1000000,reference_rows=count,positive_queries=int(positive[(support,count)].sum()),sample_queries=len(a['rows'])))
        bindings.extend([bind(c['routes']),bind(c['source_index'])])
        for branch,mask in [('positive_optional_payload',positive[(support,count)]),('mandatory_owner_only',~positive[(support,count)])]:
            for j,selector in enumerate(audit.SELECTORS):
                for k,clock in enumerate(['wall','cpu']):
                    if not mask.any():continue
                    values=np.median(a['allocation_seconds'][:,:,j,k],axis=0)[mask]
                    branch_rows.append(dict(support_rows=support*1000000,reference_rows=count,kind='allocation',selector=selector,
                        clock=clock,branch=branch,queries=int(mask.sum()),median_seconds=float(np.median(values)),
                        p95_seconds=float(np.quantile(values,.95)),maximum_seconds=float(values.max())))
        for record in d['summary']:
            for clock in ['cpu','wall']:
                s=record[clock];central=s['per_query_median_across_passes_quantiles'];variation=s['per_query_maximum_minus_minimum_quantiles']
                rows.append(dict(support_rows=d['support_rows'],reference_rows=d['reference_rows'],kind=record['kind'],selector=record['selector'],clock=clock,
                    median_seconds=central[0],p95_seconds=central[1],maximum_seconds=central[2],
                    repeat_range_median_seconds=variation[0],repeat_range_p95_seconds=variation[1],
                    **{f'pass{j+1}_{name}_seconds':v for j,values in enumerate(s['per_pass_quantiles']) for name,v in zip(['median','p95','max'],values)},
                    summary=str(c['output'])))
    for count in [1000000,4000000]:
        if not all((support,count) in arrays for support in [2,4]):continue
        low,high=(arrays[(support,count)] for support in [2,4])
        for key in ['rows','query_ids']:np.testing.assert_array_equal(low[key],high[key])
        identities=[next(d['identity'] for d in cells if d['support_rows']==support*1000000 and d['reference_rows']==count) for support in [2,4]]
        for key in ['query_ids_sha256','reference_ids_set_sha256']:assert identities[0][key]==identities[1][key]
        for kind,key,selectors in [('allocation','allocation_seconds',audit.SELECTORS),('source_context','context_seconds',['coarse','fine'])]:
            for j,selector in enumerate(selectors):
                for k,clock in enumerate(['wall','cpu']):
                    lo=np.median(low[key][:,:,j,k],axis=0);hi=np.median(high[key][:,:,j,k],axis=0)
                    assert (lo>0).all()
                    for branch,mask in [('all',np.ones(len(lo),bool)),('positive_at_both_supports',positive[(2,count)]&positive[(4,count)])]:
                        if not mask.any():continue
                        matched.append(dict(reference_rows=count,kind=kind,selector=selector,clock=clock,branch=branch,
                            ratio_of_query_medians=float(np.median(hi[mask])/np.median(lo[mask])),
                            median_paired_query_ratio=float(np.median(hi[mask]/lo[mask])),p95_paired_query_ratio=float(np.quantile(hi[mask]/lo[mask],.95)),
                            identity_matched_queries=int(mask.sum()),interpretation='Descriptive cached-kernel timing ratio, not a fitted complexity law or hardware uncertainty interval.'))
    tables={}
    for name,data in [('timings',rows),('support-ratios',matched),('branches',branch_rows)]:
        buffer=io.StringIO();w=csv.DictWriter(buffer,fieldnames=list(data[0]) if data else ['status']);w.writeheader();w.writerows(data)
        path=ROOT/'delivery'/('routing-kernel-'+name+'.csv');path.write_text(buffer.getvalue());tables[name]=bind(path)
    figures=[]
    if rows:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        from matplotlib.lines import Line2D
        fig,axes=plt.subplots(1,2,figsize=(11,5));colors=dict(zip(audit.SELECTORS,['#777777','#225f9b','#42875f','#9a8646','#a3508e']))
        for ax,stat,label in zip(axes,['median_seconds','p95_seconds'],['Median query','95th-percentile query']):
            for selector,color in colors.items():
                for support in [2000000,4000000]:
                    data=sorted([r for r in branch_rows if r['branch']=='positive_optional_payload' and r['selector']==selector and r['support_rows']==support and r['clock']=='cpu'],key=lambda r:r['reference_rows'])
                    if not data:continue
                    ax.plot([r['reference_rows']/1e6 for r in data],[1000*r[stat] for r in data],color=color,
                        marker='o' if support==2000000 else '^',ls='-' if support==2000000 else '--',lw=1,markersize=5)
            ax.set_title(label);ax.set_xlabel('Reference workload (millions)');ax.set_ylabel('Cached allocation CPU time (ms)')
            ax.set_xticks([1,4]);ax.grid(alpha=.2);ax.spines[['top','right']].set_visible(False)
        fig.legend(handles=[Line2D([],[],color=color,marker='o',ls='',label=selector) for selector,color in colors.items()],
            loc='upper center',bbox_to_anchor=(.5,.96),ncol=3,frameon=False,fontsize=9)
        fig.suptitle('Allocation work when optional payload is available',y=1.03)
        fig.text(.5,-.025,'Post-hoc branch description; each query uses its median over three passes. Circles: 2M; triangles: actual 4M.\nThe positive-budget subset varies by support. Context, incumbent construction, setup and final bookkeeping are excluded.',ha='center',fontsize=9,color='.3')
        fig.subplots_adjust(top=.70,bottom=.20,wspace=.30)
        for ext in ['png','svg']:
            path=ROOT/'delivery'/('routing-kernel-cost.'+ext);fig.savefig(path,dpi=170,bbox_inches='tight');figures.append(bind(path))
        plt.close(fig)
    lines=['# Cached routing-kernel cost across scales','',f'Observed {now()}. {len(cells)} of four matched cells complete. These are operator timings, not end-to-end query latency.','',
        'The original route timers cover several policies and shared context together. This audit measures each declared allocation kernel separately on the same 512 fixed sampled query rows, with three passes per cell. Context order, query order and selector order are deterministically shuffled. Every selected union must equal the previously frozen production union. No quality score or gate changes.','',
        'Context lookup and allocation have separate clocks. Allocation includes the existing mixture and input-mask preparation, incumbent checks and solver. It excludes source-anchor lookup, file/index loading, setup and JIT, fitting, final exact-cover bookkeeping, coordinate placement, exact scoring, network payload and GUI work. The arrays may already be cached; there is no cold-cache claim. Incumbent unions are read from existing artifacts: constructing the earlier quadrant and mixed selectors for a new query is additional work. A short priced-selector time therefore describes its incremental kernel and does not establish a faster complete query pipeline.','',
        '| Support / references | Allocation kernel | Median CPU ms | p95 CPU ms | Median wall ms | p95 wall ms | p95 repeat CPU range ms |',
        '|---|---|---:|---:|---:|---:|---:|']
    for r in rows:
        if r['kind']!='allocation' or r['clock']!='cpu':continue
        wall=next(v for v in rows if v['kind']==r['kind'] and v['selector']==r['selector'] and v['support_rows']==r['support_rows'] and v['reference_rows']==r['reference_rows'] and v['clock']=='wall')
        lines.append(f"| {r['support_rows']//1000000}M / {r['reference_rows']//1000000}M | {r['selector']} | {1000*r['median_seconds']:.3f} | {1000*r['p95_seconds']:.3f} | {1000*wall['median_seconds']:.3f} | {1000*wall['p95_seconds']:.3f} | {1000*r['repeat_range_p95_seconds']:.3f} |")
    lines+=['','The overall medians straddle a branch boundary: the allocator can skip optional search when bulk12 contains only the mandatory owner. This post-hoc descriptive check validates the residual payload independently from saved point populations. It changes no timing sample, score or gate.','',
        '| Support / references | Queries with positive optional payload | Sample queries |','|---|---:|---:|']
    for b in branch_counts:lines.append(f"| {b['support_rows']//1000000}M / {b['reference_rows']//1000000}M | {b['positive_queries']} | {b['sample_queries']} |")
    lines+=['','The branch CSV retains both positive-budget and mandatory-only cases. The figure shows the positive-budget subset to avoid interpreting a change in branch prevalence as an allocation speedup. Support-ratio exports also retain the intersection of queries with positive budgets at both supports. These are conditional descriptions, not a newly fitted scaling law.','']
    if figures:lines+=['','![Cached selector CPU time for positive optional budgets](routing-kernel-cost.png)','']
    lines+=['| Support / references | Context | Median CPU ms | p95 CPU ms |','|---|---|---:|---:|']
    for r in rows:
        if r['kind']=='source_context' and r['clock']=='cpu':
            lines.append(f"| {r['support_rows']//1000000}M / {r['reference_rows']//1000000}M | {r['selector']} | {1000*r['median_seconds']:.3f} | {1000*r['p95_seconds']:.3f} |")
    lines+=['','| Support / references | Loading, verification and preparation wall seconds | CPU seconds | Replayed allocations |',
        '|---|---:|---:|---:|']
    for d in cells:lines.append(f"| {d['support_rows']//1000000}M / {d['reference_rows']//1000000}M | {d['preparation_wall_seconds']:.3f} | {d['preparation_cpu_seconds']:.3f} | {d['allocation_replays']:,} |")
    lines+=['','Three passes in one scheduler job characterize repeat variation under that run. They are not independent hardware trials, seeds or datasets. CPU time and wall time can respond differently to scheduling and contention. The table first takes the median across passes for each query, then reports quantiles across queries; it does not pool all passes into one query population.','',
        'Matched support ratios verify identical sampled query IDs and reference ID sets. The two reference workloads use different reference populations. Their connecting lines and timing ratios are descriptive; this audit fits no exponent and makes no universal scaling-law claim. The indexed context also depends on the number of touched postings, so reference count alone does not determine query work.','',
        '[All pass and repeat summaries](routing-kernel-timings.csv) · [Post-hoc branch summaries](routing-kernel-branches.csv) · [Matched support ratios](routing-kernel-support-ratios.csv) · [Protocol](../registrations/routing-kernel-cost-intent-v1.json) · [Qualification](../reports/routing-kernel-cost-qualification-v1.json) · [Quadrant quality](anchor-quadrant-routing.md) · [Mixed quality](mixed-resolution-routing.md) · [Finer-grid quality](priced-fine-routing.md)','']
    document=ROOT/'delivery/routing-kernel-cost.md';document.write_text('\n'.join(lines))
    write(ROOT/'reports/routing-kernel-cost-delivery-latest.json',dict(status='complete',source=bind(__file__),inputs=bindings,
        completed_cells=len(cells),posthoc_branch_counts=branch_counts,residual_payload_independently_verified=True,
        tables=tables,figures=figures,document=bind(document),observed_utc=now()))
    print('Kernel cost report',len(cells),'cells;',len(rows),'timing records',flush=True)


if __name__=='__main__':run()
