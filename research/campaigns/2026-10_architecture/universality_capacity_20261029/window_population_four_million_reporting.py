"""Unbound presentation of fixed-atlas population and static lookup results."""
from .common import *
from .window_population_reporting import interval

LABELS=dict(global_d2='Native 65,536-support 2D overview',global_d3='Native 65,536-support 3D context',overview_window='Overview in window',
    local_anchor_overview='Overview via local anchors',local_bary='Local 2D barycenter',local_attraction='Local 2D attraction',
    d3_barycenter='Local 3D barycenter',d3_attraction='Local 3D attraction')


def refresh():
    reg=ROOT/'registrations/hierarchy-window-four-million-v1.json'
    if not reg.exists():return []
    r=read(reg);f=r['forecasts'];events=[]
    lines=['# Can fixed windows retain detail at four million points?','',
        f'[Plan and controls](window-four-million-proposal.md) · [Frozen registration]({reg}) · [One-million results](window-population.md) · [3D detail](overview-detail-dimension.md) · [Resource accounting](resource-accounting.md)','',
        'The same 2D overview, 16 windows, 65,536 training points and fitted local coordinates receive four million unseen references. No map is refitted. Four 2D controls separate filtering, local anchors, learned local geometry and arrival optimization. Valid 3D local projections add the matched dimension-by-arrival comparison. Dimensional inclusion depends on projection validity, not quality.','',
        'All comparisons use the same 1,024 previously exposed density-development families. Current four-million source targets are separate from the original one-million targets scored under four-million competition. Every retained old one-million coordinate and all query outputs must reproduce exactly. Conditional family intervals describe these fixed fits and roles; they do not measure fit/draw variation or confirmation.','',
        f"Full new bounds: {f['new_cpu_core_hours_bound']:.3f} CPU-core hours and {f['new_gpu_stage_hours_bound']:.3f} GPU-stage hours. Full enrolled forecast at admission: {f['campaign_cpu_core_hours_full_enrolled_bound']:.3f}/232 CPU-core hours before the eight-hour closeout reserve, {f['campaign_gpu_stage_hours_full_enrolled_bound']:.3f}/24 GPU-stage hours. Storage including all future stage reservations and closeout: {f['prospective_storage_with_all_reservations_and_closeout_gib']:.3f}/6 GiB.",'',
        'Existing truth, fits and global context profiles are inherited. New source reads, searches, projection, evaluation and failed attempts are charged. Earlier H6 full coordinate caches were retired; their query/ID members and all quality evidence remain. This study does not claim to verify the deleted full-cache bytes. [Completed-cache contract](completed-wide-cache-retirement.md).','']
    for omission in r['omissions']:lines += [f"Registered limitation: {omission['dataset']} / {omission['scope']}: {omission['reason']}",'']
    for ds,label in [('openalex','OpenAlex'),('monet','MONET')]:
        out=ROOT/'hierarchy'/ds/'window-four-million-v1';lines+=['## '+label,'']
        successor=ROOT/'hierarchy'/ds/'window-four-million-reference-cache-v2'
        def score_path(name):
            path=successor/name
            return path if path.exists() else out/name
        if (ROOT/'registrations/hierarchy-window-reference-cache-execution-v2.json').exists():
            lines += ['Original local scores hit their fixed cost gate. A separately registered, qualified reference-identity cache execution can supply profiles below; each linked record identifies its execution. Original failures and spending remain intact. [Cost diagnosis, qualification and unchanged gates](window-rank-cost.md).','']
        for dim in r['dimensions'][ds]:
            p=out/f'projection-d{dim}.json'
            if p.exists():
                v=read(p);lines += [f"The {dim}D projection completed in {v['elapsed_seconds']:.1f}s, including {v['source_read_seconds']:.1f}s source reading and {v['placement_seconds']:.1f}s placement. All old one-million coordinates, owners and query optimizer statistics matched exactly; singleton, reversed, duplicated and mixed arrivals also matched. [Projection evidence]({p}).",'']
        for pop in ('1000000','4000000','4000000-fixed1000000'):
            lines += ['### '+pop,'','| Map | B15, % | B250, % | B2000, % | Zero B15, % | Coverage, % |','|---|---|---|---|---|---|']
            for model,name in LABELS.items():
                p=score_path(pop+'-'+model+'.json')
                if not p.exists():lines.append(f'| {name} | Pending or unavailable | — | — | — | — |');continue
                g=read(p)['groups']['all'];a=g['recall_uncertainty']['mean']
                lines.append(f"| [{name}]({p}) | {100*a[0]:.3f} | {100*a[1]:.3f} | {100*a[2]:.3f} | {100*g['zero_recovery_fraction'][0]:.3f} | {100*g['coverage_uncertainty']['mean'][0]:.3f} |")
            lines += ['','Linked profiles retain all six budgets, uncertainty, tails, inverse-budget unreachable fractions, source-distance excess, collisions and source/overview cohorts.','']
            p=score_path(pop+'-contrasts.json')
            if p.exists():
                v=read(p);lines += ['| Controlled change | B15, pp [95% CI] | B250 | B2000 | Original exploratory margins |','|---|---|---|---|---|']
                for c in v['comparisons']:
                    ci=c['groups']['all'];gate=c['useful_frontier'];message='Explanatory interaction' if gate is None else ', '.join(k+': '+('pass' if passed else 'not passed') for k,passed in gate.items())
                    lines.append(f"| {c['name']} | {interval(ci,0)} | {interval(ci,1)} | {interval(ci,2)} | {message} |")
                for c in v['unavailable']:lines.append(f"| {c['name']} | Unresolved | — | — | Missing cell |")
                lines += ['',f'[Full paired effects and cohorts]({p}). A failed margin applies to the named contrast and population; missing cells remain unresolved.','']
                if pop=='4000000':events.append((str(p),f"### {label} — fixed windows at four million unseen references\n\n**What did we test?** Larger candidate populations under the same overview, windows, support and local fits. **What changed?** Reference count, with current and fixed-one-million source targets kept separate. **What did we learn?** [Matched contrasts]({p}) separate filtering, anchors, geometry, arrival and dimension; consult absolute tails and coverage alongside relative gains. **How certain?** Conditional intervals on the same1,024 exposed families, not new-fit confirmation. **What remains unanswered?** Further populations, semantic continuity and useful multiwindow ranking. **Distinguishing observation:** The paired fixed-target density effects distinguish extra competition from changing source neighbors.\n"))
        p=score_path('density-contrasts.json')
        if p.exists():
            v=read(p);lines += ['### Density and competition','','| Map / change | B15, pp [95% CI] | B250 | B2000 |','|---|---|---|---|']
            for c in v['comparisons']:lines.append(f"| {c['model']} / {c['name']} | {interval(c['paired'],0)} | {interval(c['paired'],1)} | {interval(c['paired'],2)} |")
            lines += ['',f'[Fixed-target identities, coverage and fixed-budget monotonicity]({p}). Fractional-population budgets grow; only B15/B250/B2000 have the fixed-budget monotonicity interpretation.','']
        p=out/'spatial-lookup.json'
        if p.exists():
            import statistics
            v=read(p);lines += ['### Static coordinate lookup','','| Map / population | Build index, s | B15, one query, ms | B2000, 1,024 queries, ms |','|---|---|---|---|']
            for c in v['cells']:
                def median_ms(k,b):return 1000*statistics.median(a['seconds'] for a in c['observations'] if a['k']==k and a['batch']==b)
                lines.append(f"| {c['model']} / {c['reference_rows']:,} | {c['index_build_seconds']:.3f} | {median_ms(15,1):.3f} | {median_ms(2000,1024):.3f} |")
            lines += ['',f'[All timings, index construction, loads, dense tie checks and memory scope]({p}). These are existing coordinate neighbors in a fixed owner window. No source-space reranking or coordinate changes occur. Warm timings are three ordered shared-host observations, not latency tails or causal speedups. Arrival insertion, source encoding, rendering, network and clicked-reference self-exclusion are excluded.','']
    lines += ['Validity, mechanism, utility and promotion remain separate. Dimension changes geometry, scale and optimization realization. Fixed arrival steps do not establish convergence. This exploratory study does not assess promotion.','']
    lines += ['Artifact availability: The completed H14 3D full four-million coordinate payloads were retired after all consumers completed. Exact one-million reference prefixes, all query/alignment members, fitted charts and scientific profiles remain. [Retention ledger and replay requirements](closed-chart-retirement.md). This is not a lossless full-cache archive.','']
    (DOCS/'window-four-million.md').write_text('\n'.join(lines));return events
