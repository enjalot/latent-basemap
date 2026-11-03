"""Living report of fixed-anchor arrival objectives and their serving cost."""
from .common import *


def interval(value,index):
    lo,hi=value['ci95_percentile'][index]
    return f"{100*value['mean'][index]:+.3f} [{100*lo:+.3f}, {100*hi:+.3f}]"


def refresh():
    registration=ROOT/'registrations/hierarchy-anchor-objective-v1.json'
    if not registration.exists():return []
    r=read(registration);f=r['forecast'];events=[]
    lines=['# Can a new point use fixed chart anchors more effectively?', '',
        f'[Frozen experiment]({registration}) · [Window/geometry controls](overview-charts.md) · [Seam tradeoff](seam-taper.md) · [Support/index scaling](native-support.md) · [Resources](resource-accounting.md)', '',
        'Weighted averaging is one way to place an unseen point in a frozen local chart. This study tests a bounded coordinate objective while holding the existing 2D chart, source-neighbor identities, affinity weights and window membership fixed. It runs in both datasets and under both the source-space and learned-overview partitions.', '',
        '| Rule | Fixed positive anchors | Negative anchors | Geometry |', '|---|---|---|---|',
        '| Inherited barycenter | Original source15 and exponential weights | None | Existing chart |',
        '| Attraction | Same15 and weights | None in objective | Same chart |',
        '| Attraction + repulsion | Same15 and weights | Fixed128 training nonneighbors | Same chart |', '',
        'The last contrast isolates the added repulsion term under this specific objective. This is an explicit proxy objective, not native UMAP transform. Its negative roster is fixed from training IDs and excludes the positive anchors. Each query is optimized independently for at most 32 iterations; no other arrival participates and no existing chart point moves. A new placement rule can still move arrivals relative to the old rule.', '',
        'The study reuses the original barycentric quality profiles. The numerical qualification checks analytic gradients against an independent finite-difference objective, descent, negative exclusions and order/membership invariance. These fixtures are implementation checks, not seed or dataset replication.', '',
        f"Registered bounds: {f['new_cpu_core_hours_bound']:.3f} CPU-core hours, {f['new_gpu_stage_hours_bound']:.3f} GPU-stage hours and {f['new_disk_gib_bound']:.2f} GiB. Cost-gate failures remain unresolved. No optimizer or negative-roster sweep is admitted.", '']
    qualification=ROOT/'reports/hierarchy-anchor-objective-qualification-v1.json'
    lines += [f"Qualification: **{read(qualification)['status'] if qualification.exists() else 'pending'}**.", '']
    completed=[ROOT/'hierarchy'/ds/('anchor-objective-'+partition+'-v1')/'262144-contrasts.json'
               for ds in ('openalex','monet') for partition in ('source','overview')]
    if all(p.exists() for p in completed):
        lines += ['At262,144 clean unseen references, attraction-only placement improves B15 and B250 in both datasets under both partitions. This locates a useful part of the insertion loss in the coordinate rule even with the existing anchors and charts held fixed. The added repulsion term does not supply most of the improvement: its B15 effect is unresolved in three settings and small in OpenAlex overview windows, while B250 falls in all four.', '',
                  'The broad profile remains mixed. OpenAlex improves B2000; MONET source windows have an unresolved broad effect, and MONET overview windows lose a small amount. This is evidence for independent fixed-anchor optimization, with a simpler attraction rule worth further study. It is not proof of convergence, full-corpus reliability, seam continuity or a need for this particular repulsion recipe.', '']
    for ds in ('openalex','monet'):
        for partition in ('source','overview'):
            folder=ROOT/'hierarchy'/ds/('anchor-objective-'+partition+'-v1')
            lines += ['## '+ds+' / '+partition+' windows', '',
                '| Population / contrast | B15 change, pp [95% CI] | B250 | B2000 | Evidence |', '|---|---|---|---|---|']
            any_result=False
            for pop in ('65536','262144','262144-fixed65536'):
                p=folder/(pop+'-contrasts.json')
                if not p.exists():continue
                any_result=True
                for pair in read(p)['comparisons']:
                    name=pair['name'];c=pair['paired']
                    lines.append(f'| {pop} / {name} | {interval(c,0)} | {interval(c,1)} | {interval(c,2)} | [Full paired profile]({p}) |')
                    if pop=='262144':
                        events.append((str(p)+':'+name,
                            f"### {ds}, {partition} windows — {name}\n\n**What did we test?** Independent fixed-anchor placement at 262,144 clean unseen references. **What changed?** The coordinate objective, with chart geometry, positive anchors/weights and windows held fixed. **What did we learn?** B15 changes {interval(c,0)}pp, B250 {interval(c,1)}pp and B2000 {interval(c,2)}pp. **How certain?** Conditional paired intervals on 4,096 exposed query families, without fit/draw uncertainty. **Unanswered:** Serving cost, bounded-optimizer behavior and whether effects depend on the fixed negative roster. **Distinguishing observation:** Attraction-only versus added-repulsion effects, optimizer descent/stop distributions, and consistency across the two frozen partitions. [Evidence]({p}).\n"))
            if not any_result:lines += ['| All registered populations | Pending | — | — | — |']
            lines += ['', '| Population / rule | B15 recovery | B250 | B2000 | Zero B15 | Evidence |', '|---|---|---|---|---|---|']
            for pop in ('65536','262144','262144-fixed65536'):
                for model in ('attraction','repulsion'):
                    p=folder/(pop+'-'+model+'.json')
                    if not p.exists():continue
                    s=read(p)['groups']['all'];v=s['recall_uncertainty']['mean']
                    lines.append(f"| {pop} / {model} | {100*v[0]:.3f}% | {100*v[1]:.3f}% | {100*v[2]:.3f}% | {100*s['zero_recovery_fraction'][0]:.3f}% | [All budgets, tails, cohorts and density]({p}) |")
            p=folder/'movement.json'
            if p.exists():
                v=read(p);lines += ['', '| Rule | Median version movement / chart RMS | Iteration bound | Gradient tolerance | No accepted descent |', '|---|---|---|---|---|']
                for i,m in enumerate(('attraction','repulsion')):
                    c=v['optimizer_development'][m]['stop_counts']
                    lines.append(f"| {m} | {v['quantiles'][i][1]:.4f} | {c['0']} | {c['1']} | {c['2']} |")
                lines += ['',f'[Optimizer loss, gradient, backtracking and movement distributions]({p}). Reaching the iteration bound does not establish convergence. Objective descent is not a guarantee of neighbor recovery.', '']
            p=folder/'performance.json'
            if p.exists():
                v=read(p);lines += ['',f"Fresh-worker first repulsive arrival: {v['cold']['module_entry_to_ready_first_point_seconds']:.3f}s, including evidence/setup checks and source/support initialization. OS page cache is uncontrolled.", '',
                    '| Placement rule / arrivals | Median full warm request, ms | Range, ms |', '|---|---|---|']
                for t in v['warm']:
                    if t['rows'] not in (1,1024):continue
                    s=t['summary']['complete_request_seconds']
                    lines.append(f"| {t['model']} / {t['rows']} | {1000*s['median']:.2f} | {1000*s['minimum']:.2f}–{1000*s['maximum']:.2f} |")
                lines += ['',f"[Raw timings, component costs and persistence checks]({p}). Every warm request includes existing-embedding fetch/PCA, exact source lookup, overview/window routing and the named coordinate rule. Encoder computation, map-neighbor ranking, transport and rendering are excluded. Three shared-host observations do not estimate p95 latency.", '']
                one=next(t for t in v['warm'] if t['model']=='repulsion' and t['rows']==1)['summary']['complete_request_seconds']['median']
                batch=next(t for t in v['warm'] if t['model']=='repulsion' and t['rows']==1024)['summary']['complete_request_seconds']['median']
                lines += ['The methods were measured in a fixed order on shared hardware. These observations characterize complete requests; differences between methods are not controlled causal speedups. Use the component timings and raw ranges before attributing a difference to the optimizer.', '']
                events.append((str(p)+':scope-v1',
                    f"### {ds}, {partition} windows — complete optimized insertion cost\n\n**What did we test?** Existing-embedding fetch/PCA, exact source lookup, routing and independent placement under all three rules. **What changed?** The fixed coordinate objective; charts and support remain frozen. **What did we learn?** Repulsive placement has warm request medians {1000*one:.2f}ms for one point and {1000*batch:.2f}ms for 1,024; projection parity and reverse/singleton/mixed/reload checks pass. **How certain?** Three observations per batch/rule on shared hardware, in fixed order; no causal speedup or latency-tail claim. **Unanswered:** Whether quality justifies the added objective and whether serving latency holds under application load. **Distinguishing observation:** Completed paired quality profiles, then a separately scoped serving measurement if an implementation merits investment. [Raw stages and timing ranges]({p}).\n"))
            for filename,label in [('projection.json','Placement artifacts and complete optimizer summaries'),('density-contrasts.json','Fixed-target competition and target changes')]:
                p=folder/filename
                if p.exists():lines += [f'[{label}]({p}).','']
    lines += ['## Interpretation boundaries', '',
        '**Validity:** Exact identities and qualified ranks; fixed old geometry and independently placed arrivals. **Mechanism:** Within each partition, the coordinate objective and its added repulsion are the tested factors. Across partitions, graph, geometry and membership already differ; cross-partition outcomes are not a pure optimizer control.', '',
        '**Utility:** Full source-neighbor recovery, tails, coverage and density remain necessary alongside objective loss and serving time. Changes to the original barycenter are version changes, while arrival-order independence is tested within each fixed rule. **Promotion:** Not assessed. A failed cost gate or bounded optimizer failure does not reject pointwise optimization as a family.']
    (DOCS/'anchor-objective.md').write_text('\n'.join(lines)+'\n')
    return events
