"""Reader-facing interpretation of the registered regional exposure diagnostic."""
from .common import *


def ci(c,i):
    lo,hi=c['ci95_percentile'][i]
    return f"{100*c['mean'][i]:+.3f} [{100*lo:+.3f}, {100*hi:+.3f}]"


def refresh():
    registration=ROOT/'registrations/coverage-regional-exposure-diagnostic-v1.json'
    if not registration.exists():return []
    lines=['# Coverage selection: representation and actual exposure', '',
        f'[Frozen diagnostic registration]({registration}) · [Primary comparisons](report.md) · [Hypothesis register](register.md)', '',
        'This analysis was registered after MONET’s full development comparison showed a population-weighted loss and a near-zero equal-region mean. It tests an exposure-redistribution explanation using existing fits and outcomes. It is exploratory follow-up, with no new fit, dataset or confirmation outcome.', '',
        'Capped equal allocation changes both the selected training points and their graph. We compare row shares with actual successful positive/negative endpoint-event shares. Associations with regional quality changes can support a redistribution pattern; they do not identify exposure as the unique cause. Equal successful-update counts need not give identical positive-pair totals.', '']
    events=[]
    for ds in ('monet','openalex'):
        p=ROOT/'reports'/f'coverage-regional-exposure-{ds}-v1.json';lines+=['## '+ds,'']
        if not p.exists():lines+=['Awaiting the complete paired profile and bounded diagnostic.',''];continue
        v=read(p);e=v['equal_region'];primary=read(checked(v['paired_profile']))['groups']['dev']
        lines+=['| Estimand | B15 change, pp [95% CI] | B250 | B2000 |','|---|---|---|---|',
            f'| Population-weighted | {ci(primary,0)} | {ci(primary,1)} | {ci(primary,2)} |',
            f'| Equal eligible region | {ci(e,0)} | {ci(e,1)} | {ci(e,2)} |','',
            f"The equal-region estimate covers {len(e['eligible_regions'])} fixed regions and {e['queries']:,} queries; {e['omitted_queries']:,} queries fall in regions below the original 30-query threshold. Its intervals resample query families within those fixed regions. They are conditional on these fits and do not measure fit/draw or region-population uncertainty.",'',
            '| Change in training representation | Queries | B15 change, pp [95% CI] | B250 | B2000 |','|---|---|---|---|---|']
        for name,data in v['ratio_cohorts'].items():
            c=data['paired']
            lines.append(f"| {name} | {data['queries']} | "+(' | '.join(ci(c,i) for i in range(3)) if c else 'Insufficient queries | — | —')+' |')
        lines+=['','Underrepresented means selected/random row share at most one half; overrepresented means at least twice. Thresholds were fixed in this diagnostic before its outcomes. The middle cohort is between those ratios.','',
            '| Exposure share change | Spearman with regional B15 change | B250 | B2000 |','|---|---|---|---|']
        for name,data in v['associations'].items():
            lines.append('| '+name+' | '+' | '.join(f'{x:+.3f}' if x is not None else 'Undefined' for x in data['spearman_vs_recall_change'])+' |')
        lines+=['', 'These are descriptive associations across eligible geometric regions, without p-values or a causal interpretation. Graph targets, regional density, and optimization are not held constant. The full artifact retains event totals, per-row exposure, region identities, eligibility and all original paired features.', '',f'[Full diagnostic and identities]({p}).','']
        events.append((str(p),f"### {ds} — coverage and training-exposure redistribution\n\n**What did we test?** Whether selected support changes actual training exposure in a pattern associated with regional quality. **What changed?** Analysis only, registered after the exposed development finding. **What did we learn?** Population-weighted B15 changes {ci(primary,0)}pp; equal-eligible-region B15 changes {ci(e,0)}pp. **How certain?** Conditional family intervals; equal-region coverage includes {e['queries']} queries in {len(e['eligible_regions'])} fixed regions. Associations are descriptive. **Unanswered:** Exposure, changed graph targets and optimization remain entangled. **Distinguishing observation:** A future control varying sampling weights at fixed support/graph would isolate exposure more directly. [Full evidence]({p}).\n"))
    lines+=['## Decision scope','','The diagnostic can distinguish a broad population loss from a redistribution tradeoff. It cannot establish that all coverage selection fails, promote an alternative, or choose a new weight schedule using confirmation outcomes. Any changed training intervention needs a new experiment identity and forecast.']
    (DOCS/'coverage-exposure.md').write_text('\n'.join(lines)+'\n');return events
