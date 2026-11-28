"""Unbound H20 question report; complete profiles and scoped missing cells."""
from .common import *
from .window_population_reporting import interval


def refresh():
    reg=ROOT/'registrations/hierarchy-local-support-v1.json'
    if not reg.exists():return []
    r=read(reg);f=r['forecasts'];events=[];lines=['# More support behind the same fixed windows','',f'[Design](local-support-proposal.md) · [Frozen registration]({reg}) · [Paired support figure](figures/local-support-four-million.svg) · [Window synthesis](window-synthesis.md) · [Resource accounting](resource-accounting.md)','',
        'H20 keeps the native 2D overview and its 16 windows fixed while expanding the reserved training support from 65,536 to 262,144. Original training-root coordinates remain exact; added training points are placed independently through the frozen old overview. Reference/query overview positions, routing, source targets and candidate coverage stay fixed.','',
        'In each dimension the sequence is old geometry with old anchors; new geometry with the same old anchors; then the same new geometry with all 262,144 anchors. Every cell uses the fixed 32-step attraction insertion rule. This separates sequential geometry and anchor-density effects, but is not a complete fit/index factorial, equal-compute comparison or learned sharing across scales.','',
        f"Full new bounds: {f['new_cpu_core_hours_bound']:.3f} CPU-core hours, {f['new_gpu_stage_hours_bound']:.3f} GPU-stage hours and {f['new_retained_gib_bound']:.3f} GiB. Full campaign forecast at admission: {f['campaign_cpu_core_hours_full_enrolled_bound']:.3f} CPU-core and {f['campaign_gpu_stage_hours_full_enrolled_bound']:.3f} GPU-stage hours; all storage reservations plus closeout {f['prospective_storage_with_all_reservations_and_closeout_gib']:.3f}/6 GiB.",'',
        'Exactly 1,024 exposed density families, 1M/4M current source targets and fixed-old-1M targets at 4M. Conditional intervals concern these fixed maps and families; they do not include fit/draw variability or confirmation.','']
    for ds,title in [('openalex','OpenAlex'),('monet','MONET')]:
        out=ROOT/'hierarchy'/ds/'local-support-v1';lines+=['## '+title,''];prep=out/'prepare.json'
        if prep.exists():
            p=read(prep);counts=p['training_leaf_counts'];lines += [f"The 16 new training pools contain {min(counts):,}–{max(counts):,} points. Old support/root identities, reference/query owners and family exclusions passed. [Preparation]({prep}).",'']
        for pop in ('1000000','4000000'):
            lines += [f'### {int(pop):,} current references','','| Map | B15, % | B250, % | B2000, % | Zero B15, % | Coverage, % |','|---|---|---|---|---|---|']
            for dim in (2,3):
                for variant in ('old','fixed','dense'):
                    path=Path(r['inputs'][ds]['baseline_profiles'][pop][f'd{dim}']['path']) if variant=='old' else out/(pop+f'-d{dim}_{variant}.json');label=f'{dim}D / '+{'old':'old geometry + old anchors','fixed':'new geometry + old anchors','dense':'new geometry + dense anchors'}[variant]
                    if not path.exists():lines.append(f'| {label} | Pending or unavailable | — | — | — | — |');continue
                    v=read(path);g=v['groups']['all'];a=g['recall_uncertainty']['mean'];lines.append(f"| [{label}]({path}) | {100*a[0]:.3f} | {100*a[1]:.3f} | {100*a[2]:.3f} | {100*g['zero_recovery_fraction'][0]:.3f} | {100*g['coverage_uncertainty']['mean'][0]:.3f} |")
            lines += ['','Linked profiles retain absolute uncertainty, six budgets, tails, source-excess, inverse budgets, collision density, candidate counts and boundary cohorts. Coverage and candidate counts must exactly match the inherited 16-window baseline.',''];p=out/(pop+'-contrasts.json')
            if p.exists():
                v=read(p);lines += ['| Controlled change | B15, pp [95% CI] | B250 | B2000 | Registered margins |','|---|---|---|---|---|']
                for c in v['comparisons']:
                    a=c['groups']['all'];g=c['useful_frontier'];msg='Descriptive interaction' if g is None else ', '.join(k+': '+('passed' if val else 'not passed') for k,val in g.items());lines.append(f"| {c['name']} | {interval(a,0)} | {interval(a,1)} | {interval(a,2)} | {msg} |")
                lines += ['',f"[All paired cohorts and unavailable cells]({p}); scientific status: {v['scientific_status']}. Failed utility margins apply only to the named contrast.",''];chosen=[c for c in v['comparisons'] if c['name'].startswith('d3_')];finding='; '.join(c['name']+' B15 '+interval(c['groups']['all'],0)+' pp, B2000 '+interval(c['groups']['all'],2)+' pp' for c in chosen)
                events.append((str(p),f"### {title} — more support behind fixed windows at {int(pop):,} references\n\n**What did we test?** Reserved training support 65,536→262,144 in the same 16 windows, with old/dense insertion-anchor controls in both dimensions. **What changed?** Local geometry and then anchor density; root, reference/query routing and candidate coverage remained fixed. **What did we learn?** {finding or 'No completed principal comparison; inspect unavailable cells.'} **How certain?** Exact source/role/prefix controls, full-reference calibration rank witnesses and conditional intervals for 1,024 exposed families. **What remains unanswered?** Whether changed graph locality, objective scale, optimization or insertion dominate any loss; unseen broader populations and learned scale sharing. **Distinguishing observation:** Fitted-point controls could separate geometry from unseen insertion, while unchanged-geometry anchor-density contrasts already isolate the sequential placement effect. [Evidence]({p}).\n"))
        p=out/'density-contrasts.json'
        if p.exists():
            lines += ['### Crowding versus changing source targets','','| Map / effect | B15, pp [95% CI] | B250 | B2000 |','|---|---|---|---|']
            for c in read(p)['comparisons']:lines.append(f"| {c['model']} / {c['name']} | {interval(c['paired'],0)} | {interval(c['paired'],1)} | {interval(c['paired'],2)} |")
            lines += ['',f'[Full density decomposition]({p}). Fixed-budget monotonicity is checked; fractional budgets grow with population.','']
        for dim in (2,3):
            p=out/f'movement-d{dim}.json'
            if p.exists() and read(p).get('scientific_status')=='complete':
                v=read(p);a=v['mean_intervals'];lines += [f'### {dim}D movement and sibling disagreement','','| Quantity / overview RMS | Mean [95% CI] |','|---|---|']
                for i,name in enumerate(v['metric_order']):lo,hi=a['ci95_percentile'][i];lines.append(f"| {name} | {a['mean'][i]:.4f} [{lo:.4f}, {hi:.4f}] |")
                lines += ['',f'[Per-query movement and tails]({p}). All chart alignment gauges use the same original training support. Version movement is not arrival drift; sampled disagreement is not a continuous seam guarantee.','']
        p=out/'performance.json'
        if p.exists() and read(p).get('scientific_status') in ('complete','partial'):
            v=read(p);lines += ['### Complete new-point insertion','',f"Fresh-worker first {v['cold']['model']} point: {v['cold']['module_entry_to_ready_first_point_seconds']:.3f}s.",'','| Map | Arrivals | Warm median, ms |','|---|---|---|']
            for c in v['warm']:
                if c['rows'] in (1,1024):lines.append(f"| {c['model']} | {c['rows']} | {1000*c['summary']['complete_request_seconds']['median']:.3f} |")
            lines += ['',f'[All timings and minimal/resident bundle bytes]({p}). Source/PCA, overview lookup, routing and local placement count. Ordered shared-host measurements do not establish latency tails or causal speedups. Encoder, static-coordinate neighbor lookup, rendering and network are excluded.','']
        failed=[p for p in (ROOT/'jobs').glob('52-local-support-*-'+ds+'*/receipt.json') if read(p)['status']!='complete']
        if failed:lines += ['Failed attempts remain charged: '+', '.join(f'[{p.parent.name}]({p})' for p in failed)+'. Dependent missing comparisons remain unresolved.','']
    lines += ['Validity, mechanism, utility and promotion remain separate. No confirmation or promotion is assessed. Broader fitted support can alter graph/negative pools, geometry scale and optimization work; a scoped loss is not a rejection of larger support generally.','']
    retention=ROOT/'retentions/closed-support-charts-v1/complete.json'
    if retention.exists():lines += [f'**Artifact availability:** After H22/H23 consumers closed, the four full 4M projection payloads were retired. Exact 1M reference prefixes and every query/alignment member, fitted charts, graphs and scientific profiles remain. The original full payloads are unavailable. [Verified retention ledger]({retention}) · [Availability and replay limits](closed-chart-retirement.md).','']
    (DOCS/'local-support.md').write_text('\n'.join(lines));return events
