"""Describe exact-output cached routing cost without changing quality claims."""
from .common import *
from . import screened_incumbent_routing as experiment
import csv
import io
import numpy as np


def run():
    experiment.validate();bindings=[bind(experiment.INTENT),bind(experiment.MASTER),bind(experiment.QUAL)]
    rows=[];branches=[];states=[];costs=[]
    decision_path=experiment.BASE/'transfer-admitted.json';decision=read(decision_path) if decision_path.exists() else None
    if decision:bindings.append(bind(decision_path))
    for support,count in experiment.CASES:
        c=experiment.case(support,count);states.append(dict(support=support,references=count,registered=c['cost_registration'].exists(),complete=c['output'].exists()))
        if not c['output'].exists():continue
        d=read(c['output']);bindings.append(bind(c['output']));assert d['master']==bind(experiment.MASTER)
        assert d['all4096_full_records_identical'] and d['all_quality_metrics_inherited_unchanged']
        assert bind(d['arrays']['path'])==d['arrays'];a=np.load(d['arrays']['path'])
        times=a['pipeline_seconds'];med=np.median(times,axis=0);query_rows=a['rows'];branch=a['branches'][query_rows]
        s=d['summary'];rows.append(dict(support_rows=support*1000000,reference_rows=count,
            total_cpu_ratio=s['total_cpu_ratio'],p95_query_median_cpu_ratio=s['p95_query_median_cpu_ratio'],
            **{f'pass{i+1}_cpu_ratio':r for i,r in enumerate(s['each_pass_total_cpu_ratios'])},
            gate_passed=d['gate_passed'],all_4096_outputs_identical=True,
            **{'population_'+k:v for k,v in d['branch_counts'].items()},
            source_preparation_wall_seconds=d['preparation_wall_seconds'],source_preparation_cpu_seconds=d['preparation_cpu_seconds'],
            full_validation_wall_seconds=d['validation_wall_seconds'],full_validation_cpu_seconds=d['validation_cpu_seconds'],
            total_job_cpu_seconds=d['total_cpu_seconds'],total_job_wall_seconds=d['elapsed_seconds']))
        masks=[('all',np.ones(len(query_rows),bool)),('positive_optional_budget',a['remaining_payload'][query_rows]>0)]
        masks.extend((name,branch==i) for i,name in enumerate(experiment.BRANCHES))
        for name,mask in masks:
            if not mask.any():continue
            for i,algorithm in enumerate(experiment.ALGORITHMS):
                for clock,j in [('wall',0),('cpu',1)]:
                    values=med[mask,i,j]
                    branches.append(dict(support_rows=support*1000000,reference_rows=count,branch=name,queries=int(mask.sum()),
                        algorithm=algorithm,clock=clock,query_median_seconds=float(np.median(values)),
                        query_p95_seconds=float(np.quantile(values,.95)),query_max_seconds=float(values.max()),
                        three_pass_total_seconds=float(times[:,mask,i,j].sum()),
                        branch_total_ratio=float(times[:,mask,1,j].sum()/times[:,mask,0,j].sum())))
    for p in sorted((ROOT/'jobs').glob('r45-*/receipt.json')):
        d=read(p);bindings.append(bind(p));costs.append(dict(job=p.parent.name,status=d['status'],wall_seconds=d['wall_seconds'],charged_cpu_seconds=d['charged_cpu_seconds']))
    tables={}
    for name,records in [('cells',rows),('branches',branches),('scheduler-costs',costs)]:
        b=io.StringIO();w=csv.DictWriter(b,fieldnames=list(dict.fromkeys(k for r in records for k in r)) or ['status']);w.writeheader();w.writerows(records)
        p=ROOT/'delivery'/('screened-incumbent-'+name+'.csv');p.write_text(b.getvalue());tables[name]=bind(p)
    figures=[]
    if rows:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none'})
        fig,axes=plt.subplots(1,2,figsize=(10,4.7))
        labels=[f"{r['support_rows']//1000000}M / {r['reference_rows']//1000000}M" for r in rows]
        for axis,key,title,limit in [(axes[0],'total_cpu_ratio','All sampled routing work',.8),
            (axes[1],'p95_query_median_cpu_ratio','95th-percentile query CPU',1.1)]:
            for i,r in enumerate(rows):axis.scatter(i,r[key],s=65,color='#337d76' if r['gate_passed'] else '#a96935')
            axis.axhline(1,color='.6',lw=1);axis.axhline(limit,color='.5',ls=':',lw=1)
            axis.set_xticks(range(len(rows)),labels);axis.set_title(title);axis.set_ylabel('Screened / full pipeline');axis.set_xlabel('Support / reference workload');axis.grid(alpha=.15)
            axis.set_ylim(bottom=0)
        fig.suptitle('Same routing output, measured cached pipeline cost',y=.99)
        fig.text(.08,.015,'Dots are measured ratios, not confidence intervals. Three passes; all 4,096 production outputs must replay.\nDotted lines: separate frozen cost guards. Source-anchor lookup, index build, placement and transport are excluded.',fontsize=9,color='.3')
        fig.subplots_adjust(top=.80,bottom=.27,wspace=.33)
        for ext in ['png','svg']:
            p=ROOT/'delivery'/('screened-incumbent-cost.'+ext);fig.savefig(p,dpi=170,bbox_inches='tight');figures.append(bind(p))
        plt.close(fig)
    lines=['# Skipping a provably losing intermediate route','',f'Observed {now()}. This experiment preserves every selected point and request cover of the eligible fine075 router.','',
        'The [earlier kernel audit](routing-kernel-cost.md) found that fine075 adds little allocation work but depends on the more expensive quadrant and mixed-resolution intermediates. This experiment reconstructs the complete cached routing pipeline from the existing fifteen source-anchor IDs. Its alternative computes a fine-grid proposal first and skips the intermediate selectors only when a conservative bound proves they cannot win.','',
        'The related-literature idea is conservative screening from [El Ghaoui, Viallon and Rabbani’s 2010 technical report](https://www2.eecs.berkeley.edu/Pubs/TechRpts/2010/EECS-2010-126.pdf), section3.2. Their work eliminates irrelevant features in sparse learning. Here a separately derived finite-union bound eliminates unnecessary routing computations; no LASSO theorem or speed guarantee transfers.','',
        'Fine-cell FP64 utility weights are rounded upward to integer multiples of 2^-40, then aggregated into coarse cells. A rational payload price bounds every coarse union that fits the point allowance, relaxing request restrictions. The numerator is computed with exact integer arithmetic. A further integer allowance bounds the original sequential FP64 utility sum. The final strict comparison uses the grid value’s exact rational representation. Uncertain cases execute the original intermediates, and equality retains their incumbent.','',
        'Both pipelines must replay every loaded cell, marked cell, exact request node and scalar field for all4,096 original queries. Timings use the same fixed512queries and three deterministic randomized-order passes. The initial gate requires total CPU ratio at most .8, each pass at most .9, and query p95 CPU ratio at most1.10. All quality metrics, density, geometry and ownership remain unchanged.','',
        'Transfer: '+('pending initial replay and timing.' if decision is None else 'admitted to the complete matched grid.' if decision['transfer_admitted'] else 'closed by the original cost guards.'),'',
        '| Support / references | State |','|---|---|']
    for s in states:
        state='Complete' if s['complete'] else 'Queued' if s['registered'] else 'Not admitted' if decision and not decision['transfer_admitted'] else 'Conditional'
        lines.append(f"| {s['support']}M / {s['references']//1000000}M | {state} |")
    if rows:
        lines+=['','| Support / references | Total CPU ratio | Worst pass ratio | Query p95 ratio | Mandatory / certified / fallback queries | Gate |','|---|---:|---:|---:|---|---|']
        for r in rows:lines.append(f"| {r['support_rows']//1000000}M / {r['reference_rows']//1000000}M | {r['total_cpu_ratio']:.4f} | {max(r[f'pass{i}_cpu_ratio'] for i in [1,2,3]):.4f} | {r['p95_query_median_cpu_ratio']:.4f} | {r['population_mandatory_only']} / {r['population_certified_screen']} / {r['population_fallback']} | {'Pass' if r['gate_passed'] else 'Fail'} |")
    if figures:lines+=['','![Cached pipeline cost](screened-incumbent-cost.png)','']
    lines += ['Timing includes mandatory-owner selection, source contexts, all executed bound and allocation work, final exact covers and scalar bookkeeping. Index loading, preparation and JIT are reported separately; source-anchor nearest-neighbor lookup, fitting, query placement, scoring, transport and rendering are excluded. This is not end-to-end application latency.','',
        'The branch table separates mandatory-only, certified-screen and fallback queries. Branch prevalence and sampled query subsets vary by scale; conditional medians alone do not establish a speedup or scaling law. Repeat variation is conditional on the shared workstation, with no cold-cache or hardware-generalization claim. Distinct1M and4M reference populations are workload comparisons.','',
        '[Cell and setup costs](screened-incumbent-cells.csv) · [All branches and clocks](screened-incumbent-branches.csv) · [Charged scheduler work](screened-incumbent-scheduler-costs.csv) · [Unchanged quality comparison](priced-fine-routing.md)','',
        '[Frozen intent](../registrations/round45-screened-incumbent-routing-intent-v1.json) · [Independent exact-rational and integration checks](../reports/screened-incumbent-routing-qualification-v1.json)','']
    p=ROOT/'delivery/screened-incumbent-routing.md';p.write_text('\n'.join(lines))
    write(ROOT/'reports/screened-incumbent-routing-delivery-latest.json',dict(status='complete',source=bind(__file__),inputs=bindings,
        states=states,cells=len(rows),tables=tables,figures=figures,document=bind(p),observed_utc=now()))
    print('R45 pipeline-cost report',len(rows),'cells.',flush=True)


if __name__=='__main__':run()
