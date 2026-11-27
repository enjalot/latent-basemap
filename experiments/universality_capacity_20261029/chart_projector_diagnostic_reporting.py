"""Unbound interpretation of existing learned-chart error snapshots."""
from .common import *


def refresh():
    reg=ROOT/'registrations/hierarchy-chart-projector-diagnostic-v1.json'
    if not reg.exists():return []
    version='v2' if (ROOT/'registrations/hierarchy-chart-projector-diagnostic-v2.json').exists() else 'v1'
    reg=ROOT/f'registrations/hierarchy-chart-projector-diagnostic-{version}.json'
    events=[];lines=['# Why did the small chart projectors lose local detail?','',f'[Frozen diagnostic]({reg}) · [Original quality and costs](chart-projector.md) · [Window synthesis](window-synthesis.md)','',
        'H21D examines the existing fits and coordinate snapshots. It measures training approximation error, the exposed-query error gap, neighborhood retention and errors relative to local 15-neighbor spacing. No network, source target or map coordinate is changed. The original execution stopped at a count-versus-fraction identity check before writing diagnostics. Execution v2 divides eligible source weight by k=15 for the coverage check; weighted error formulas and scientific roles are unchanged, and both failed attempts remain charged. This is a bounded diagnosis, not a new search for a favorable quality gate.','']
    for ds,title in [('openalex','OpenAlex'),('monet','MONET')]:
        p=ROOT/'hierarchy'/ds/f'chart-projector-diagnostic-{version}/diagnostic.json';lines+=['## '+title,'']
        if not p.exists():lines+=['Diagnostic pending or unresolved.',''];continue
        v=read(p);lines+=['| Dimension | Training MSE, query-window weighted | Query MSE | Gap, 95% CI | Teacher top15 retained | Median query error / teacher15 radius |','|---|---|---|---|---|---|']
        finding=[]
        for row in v['dimensions']:
            a=row['groups']['all']['statistics'];m=a['mean'];lo,hi=a['ci95_percentile'][2];radius=row['coordinate_error_radii'];median=radius['quantiles'][2] if radius['quantiles'] else None;lines.append(f"| {row['dimension']}D | {m[1]:.4f} | {m[0]:.4f} | {m[2]:.4f} [{lo:.4f}, {hi:.4f}] | {100*m[3]:.2f}% | {median:.2f} |" if median is not None else f"| {row['dimension']}D | No positive-radius queries | — | — | — | — |")
            finding.append(f"{row['dimension']}D retains {100*m[3]:.2f}% of the teacher's stable-ID top15; median coordinate error is {median:.2f} teacher-neighbor radii" if median is not None else f"{row['dimension']}D has no positive teacher-neighbor radii")
        lines += ['',f'[All per-query artifacts, fixed error bands, window cohorts, conditional intervals and curves]({p}). Normalized MSE uses the teacher training-target axis scales. Training error is reweighted to the query window distribution; this reduces a window-mixture confound but does not establish a causal generalization mechanism.','']
        for row in v['dimensions']:
            a=row['relative_distance_distortion'];q=a['quantiles'];lines += [f"{row['dimension']}D normalized target-distance distortion: "+(f"median {q[2]:.3f}, 90th percentile {q[3]:.3f}, 99th {q[5]:.3f}, on {a['queries']} valid queries; {a['excluded_zero_radius_or_coverage']} zero-radius/zero-coverage queries excluded explicitly." if q else 'undefined for this roster; inspect masks.'),'']
        lines += ['The target-distance diagnostic divides distances by each map’s own 15-neighbor radius, so a common translation, rotation or scale change alone cannot explain it. Coordinate error by itself is not sufficient evidence of ranking loss; retained-neighbor and actual source-recovery readouts provide separate observations.','']
        events.append((str(p),f"### {title} — chart approximation at the scale of neighborhoods\n\n**What did we test?** Existing H21 regression errors against local teacher spacing, with unchanged1M coordinates and1024 exposed families. **What changed?** Only the diagnostic readout. **What did we learn?** {'; '.join(finding)}. **How certain?** Exact snapshot/target identities, mathematical controls and conditional family intervals. **What remains unanswered?** Whether wider networks, more optimization, additional supervision or a changed target would improve the quality/cost frontier. **Distinguishing observation:** A prospectively fixed capacity-by-work comparison would separate the first two explanations; current training/query errors alone cannot. [Evidence]({p}).\n"))
    lines += ['No confirmation or promotion is assessed. Scope is the existing small-network recipe and development population; no family-wide rejection follows.','']
    (DOCS/'chart-projector-diagnostic.md').write_text('\n'.join(lines));return events
