"""Preserve original cost failures and the separately qualified execution path."""
from .common import *


def refresh():
    reg=ROOT/'registrations/hierarchy-window-rank-cost-diagnostic-v1.json'
    if not reg.exists():return []
    events=[];lines=['# Four-million score cost: repeated reference identity work','',
        f'[Diagnostic registration]({reg}) · [Four-million scientific results](window-four-million.md) · [Resource accounting](resource-accounting.md)','',
        'All four projected coordinate sets are valid. The original 24 local quality attempts stopped at their registered calibration cost gates, leaving those comparisons unresolved. A cost failure is not evidence against the maps. Their original receipts, gates and spending remain intact.','',
        'The bounded diagnostic uses the unchanged overview-window scorer on existing calibration queries. Both rosters include all 16 owner windows: one query per owner, then 256 queries. It saves timings and function attribution without development-quality outcomes.','']
    for ds,title in [('openalex','OpenAlex'),('monet','MONET')]:
        p=ROOT/'hierarchy'/ds/'window-rank-cost-diagnostic-v1/complete.json';lines+=['## '+title,'']
        if not p.exists():lines+=['Diagnostic pending.',''];continue
        r=read(p);lines+=['| Calibration roster | Wall seconds | NumPy uniqueness cumulative seconds |','|---|---|---|']
        for c in r['observations']:
            t=next(v['cumulative_seconds'] for v in c['top_cumulative'] if v['function']=='unique')
            lines.append(f"| {c['name']} / {c['query_count']} | {c['elapsed_seconds']:.3f} | {t:.3f} |")
        lines+=['',f'[Complete profiler attribution and ordered-host scope]({p}). Cumulative profiler times overlap and must not be added. Similar costs at both query counts point to substantial fixed reference work; this does not alone prove a speedup from a replacement.','']
        events.append((str(p),f"### {title} — why the four-million scorer hit its cost gate\n\n**What did we test?** Exact unchanged scoring on16and256 calibration queries, both covering all16owners. **What changed?** Query count only; profiler attribution records repeated reference validation. **What did we learn?** Costs were {r['observations'][0]['elapsed_seconds']:.1f}s and {r['observations'][1]['elapsed_seconds']:.1f}s, dominated by repeated reference uniqueness/sorting. **How certain?** Exact call attribution and ordered shared-host timing; no causal speedup or quality inference. **What remains unanswered?** Whether safely memoizing immutable identities preserves every output and admits full scoring. **Distinguishing observation:** Synthetic and full4Mreal calibration parity followed by the unchanged production cost gate. [Evidence]({p}).\n"))
    successor=ROOT/'registrations/hierarchy-window-reference-cache-execution-v2.json'
    if successor.exists():
        r=read(successor);f=r['forecasts'];lines+=['## Separate execution identity','',
            f'[Registered successor]({successor}), SHA256 `{sha(successor)}`. Full new bound {f["new_cpu_core_hours_bound"]:.3f} CPU-core hours, zero GPU hours, {f["new_retained_gib_bound"]:.3f} GiB. Failed original costs remain charged.','',
            'The successor preserves original numerical function bytecode in private namespaces. It memoizes only uniqueness, stable order and set-hash operations on an owned immutable reference-ID array; every other array operation and all distance/rank/metric arithmetic remain unchanged. No imported module or global NumPy state is patched.','',
            'Twelve synthetic current/fixed-target cases cover 2D/3D, duplicates, ties, self exclusion, zero coverage and reordered/duplicate queries. Every numerical array must match the original, with an independent map-top15 oracle. Real qualification then checks all six map variants, both datasets and both target definitions against all four million references, using one frozen calibration query per owner. Each model must pass before production.','',
            'Production keeps the original 1,800-second bound and the original 4× calibration forecast. No target, roster, budget denominator, precision, quality gate or scientific claim changes. Missing or failed qualifications leave their branch unresolved.','']
        for ds in ('openalex','monet'):
            out=ROOT/'hierarchy'/ds/'window-four-million-reference-cache-v2';passed=list(out.glob('*-qualification.json')) if out.exists() else []
            lines.append(f'- {ds}: {sum(read(p)["status"]=="passed" for p in passed)}/6 real-data model qualifications passed.')
    (DOCS/'window-rank-cost.md').write_text('\n'.join(lines)+'\n');return events
