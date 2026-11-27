"""Export existing paired cohort and false-neighbor findings without new selection."""
from .common import *
from .canonical_scaling_report import NAMES,LABELS
import csv
import io
import numpy as np


def table(path,rows):
    stream=io.StringIO();w=csv.DictWriter(stream,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
    w.writeheader();w.writerows(rows);path.write_text(stream.getvalue());return bind(path)


def run():
    latest=read(ROOT/'reports/canonical-scaling-delivery-latest.json');assert bind(latest['report']['path'])==latest['report']
    canonical=read(latest['report']['path']);inputs=[latest['report']];rows=[];cohorts=[]
    for cell in canonical['rows']:
        if cell['training_rows']!=4000000:continue
        p=ROOT/'reports/benchmark-support-scaling'/(cell['dataset']+'-'+cell['method']+'.json');d=read(p)
        assert d['status']=='complete' and d['exact_source_truth_identical_across_scales']
        assert d['scales'][-2:]==[2000000,4000000] and len(d['budget_labels'])==6
        inputs.append(bind(p));rows.append(dict(dataset=d['dataset'],method=d['method'],
            B15_zero_fraction_2m=d['zero_fraction'][-2][0],B15_zero_fraction_4m=d['zero_fraction'][-1][0],
            FFR1_zero_fraction_2m=d['zero_fraction'][-2][5],FFR1_zero_fraction_4m=d['zero_fraction'][-1][5],
            source_excess_2m=d['source_excess_means'][-2],source_excess_4m=d['source_excess_means'][-1],
            source_excess_change=d['source_excess_change'],source_excess_change_ci_low=d['source_excess_change_ci95'][0],
            source_excess_change_ci_high=d['source_excess_change_ci95'][1],
            recall50_budget_p50=cell['recall50_budget_p50'],recall50_budget_p95=cell['recall50_budget_p95'],
            declared_cohort_groups=len(d['cohorts']),supported_cohort_groups=sum(x['supported'] for x in d['cohorts'])))
        for group in d['cohorts']:
            assert group['supported']==(group['families']>=30)
            ci=group.get('paired_ci95')
            if ci is not None:assert np.asarray(ci).shape==(6,2)
            for j,budget in enumerate(LABELS):
                cohorts.append(dict(dataset=d['dataset'],method=d['method'],field=group['field'],label=group['label'],
                    queries=group['queries'],families=group['families'],supported=group['supported'],budget=budget,
                    mean_2m=group['means'][-2][j],mean_4m=group['means'][-1][j],
                    four_million_minus_two_million=group['four_million_minus_two_million'][j],
                    zero_fraction_2m=group['zero_fraction'][-2][j],zero_fraction_4m=group['zero_fraction'][-1][j],
                    paired_ci95_low=None if ci is None else ci[j][0],paired_ci95_high=None if ci is None else ci[j][1]))
    assert len(rows)==26
    summary=table(ROOT/'delivery/canonical-cohort-summary.csv',rows)
    detail=table(ROOT/'delivery/canonical-cohorts.csv',cohorts)
    lines=['# Canonical query tails, cohorts and false-neighbor severity','',
        f'All 26 matched support comparisons are complete. This report exports their existing statistics and intervals; it adds no hypothesis test or admission gate. Observed {now()}.','',
        'Every comparison uses the same 4,096 public development queries, 1M heldout references and exact source truth within its dataset. “Zero B15” is the fraction of queries recovering none of their source-top15 mass with 15 candidates. Source-distance excess is the mean positive cosine-distance excess of the actual returned map top 15 above the true source-neighbor cutoff; lower is better.','',
        '| Dataset | Method | Zero B15, 2M → 4M | Zero FFR1%, 2M → 4M | Source excess, 2M → 4M | Excess change, paired 95% interval |','|---|---|---:|---:|---:|---|']
    for r in rows:
        lines.append(f"| {NAMES[r['dataset']]} | {r['method']} | {100*r['B15_zero_fraction_2m']:.2f}% → {100*r['B15_zero_fraction_4m']:.2f}% | {100*r['FFR1_zero_fraction_2m']:.2f}% → {100*r['FFR1_zero_fraction_4m']:.2f}% | {r['source_excess_2m']:.4f} → {r['source_excess_4m']:.4f} | [{r['source_excess_change_ci_low']:+.4f}, {r['source_excess_change_ci_high']:+.4f}] |")
    lines+=['',f'The complete CSV retains {len(cohorts)} cohort × budget records, including groups with fewer than 30 query families. Those small groups have point estimates but no interval. Cohorts can overlap, and the intervals are pointwise, conditional on one map fit, and uncorrected for multiple comparisons. Counting cohort rows does not count independent populations.','',
        'Mean recall, zero-recall mass and high-percentile candidate requirements measure different failures. For example, at 4M training the Fineweb U2-n60 map has 6.715% B15, while its median query needs 68,321 candidates to recover 50% of source-top15 mass and its 95th percentile needs 628,647. The neural N2 map has lower B15 (4.720%) but corresponding budgets of 417 and 189,986. An overall mean or a single small budget would miss that distinction.','',
        '[All cohort values and inherited intervals](canonical-cohorts.csv) · [All 26 tail/severity summaries](canonical-cohort-summary.csv) · [Scaling plots and candidate-budget tails](canonical-scaling.md) · [Metric coverage](metric-scope-coverage.md) · [Definitions](metric-card.md)','']
    doc=ROOT/'delivery/canonical-cohorts.md';doc.write_text('\n'.join(lines))
    write(ROOT/'reports/canonical-cohorts-latest.json',dict(status='complete',conditions=26,cohort_budget_records=len(cohorts),
        source=bind(__file__),inputs=inputs,summary=summary,detail=detail,document=bind(doc),observed_utc=now()))
    print('Canonical cohort export:',len(rows),'conditions,',len(cohorts),'cohort-budget records',flush=True)


if __name__=='__main__':run()
