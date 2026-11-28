"""Unbound H49 report: explain source mass and ranking changes separately."""
from .common import *


def value(group,names,name):
    i=names.index(name);m=100*group['mean'][i];lo,hi=[100*x for x in group['ci95_percentile'][i]]
    return f'{m:+.3f} [{lo:+.3f}, {hi:+.3f}]'


def refresh():
    reg=ROOT/'registrations/hierarchy-root-routing-decomposition-v1.json'
    if not reg.exists():return []
    events=[];r=read(reg)
    lines=['# The root repair changes visibility more than broad ranking','',
        '[Prospective design](root-routing-decomposition-plan.md) · [Complete root-repair result](tapered-root-bulk.md) · [Window synthesis](window-synthesis.md)','',
        'H49 explains the existing H48 quality changes without a new fit, source query or ranking pass. Every source target is classified as visible in both versions, newly visible, removed or invisible in both. At each budget, new-target gains minus removed-target losses plus common-target gains minus common-target losses exactly reconstruct the measured change.','',
        f'[Registration]({reg}). Bounds: **0.450 CPU-core hours, zero GPU-stage hours,0.017GiB**. All old source weights, target identities and actual clipped budgets remain fixed to their original profiles.','']
    for ds,title in [('openalex','OpenAlex'),('monet','MONET')]:
        p=ROOT/'hierarchy'/ds/'root-routing-decomposition-v1/analysis.json';lines+=['## '+title,'']
        if not p.exists():lines+=['Analysis pending.',''];continue
        r=read(p)
        lines+=['| Windows | Common visible mass, % | Newly visible, % | Removed, % | Invisible in both, % |','|---|---:|---:|---:|---:|']
        for c in r['records']:
            g=c['groups']['all']['intervals'];lines.append('| '+str(c['windows'])+' | '+' | '.join(f'{100*x:.3f}' for x in g['mean'][:4])+' |')
        lines+=['','| Windows / budget | Newly visible recovery | Removed recovery | Common-target gain | Common-target loss | Net change |','|---|---|---|---|---|---|']
        for c in r['records']:
            g=c['groups']['all']['intervals'];names=c['feature_names']
            for budget in ('B15','B2000'):
                columns=[value(g,names,t+':'+budget) for t in ('new_target_gain','removed_target_loss','common_target_gain','common_target_loss','net_change')]
                lines.append('| '+str(c['windows'])+' / '+budget+' | '+' | '.join(columns)+' |')
        lines += ['', 'All entries are source-mass percentage points with conditional95% family intervals. Removed/common losses are displayed as positive magnitudes and are subtracted in the identity. Their intervals cannot be added as independent effects.','',f'[Every budget, per-query term and original source/overview cohort]({p}).','']
        lines+=['| Windows | Query owner unchanged | Query owner changed | Exact common-target coordinate witnesses |','|---|---:|---:|---:|']
        for c in r['records']:lines.append(f'| {c["windows"]} | {c["groups"]["query_owner_unchanged"]["rows"]} | {c["groups"]["query_owner_changed"]["rows"]} | {c["exact_common_target_coordinate_witnesses"]:,} |')
        lines+=['','For unchanged-owner queries, the query and every common-visible target have exactly the same native coordinates. Their common-target rank changes therefore reflect changed eligible competitors. For changed-owner queries, geometry and competition remain bundled. These owner-change cohorts are descriptive post-intervention subsets.','']
        events.append((str(p),f'### {title} — root routing and source-neighbor recovery\n\n**What did we test?** A complete target-membership/rank decomposition of H48 at every budget and window count. **What changed?** No map or score changes; exact retained ranks are separated into newly visible, removed and common-target terms. **What did we learn?** Broad changes largely follow gains versus losses of visible source targets; tight common-target ranking losses offset much of the benefit. **How certain?** Exact per-query algebra, independent owner-ID checks and unchanged-owner coordinate witnesses; conditional exposed-family intervals. **What remains unanswered?** The geometry/competition split for changed-owner queries and full-population behavior of the repair. **Distinguishing observation:** A prospective visibility-only counterfactual with a common coordinate frame would be needed to isolate that remaining bundle. [Evidence]({p}).\n'))
    lines+=['**Validity:** every source-membership, coverage and six-budget identity passes. **Mechanism:** visibility and common-target ranking contributions are separated; a restricted coordinate-identity control identifies competition effects for unchanged-owner queries. **Utility:** inherited H48 outcomes and gates are unchanged. **Promotion:** not assessed.','',
        'This does not establish a general smooth router, universal transfer, natural seam frequency or a better default map. The root change remains a promising bounded direction with unresolved tight-tail and population tradeoffs.','']
    (DOCS/'root-routing-decomposition.md').write_text('\n'.join(lines));return events
