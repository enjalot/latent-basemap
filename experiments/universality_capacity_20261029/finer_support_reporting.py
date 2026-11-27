"""Unbound report for support scaling in the existing finer atlas."""
from .common import *
from .window_population_reporting import interval


def refresh():
    reg=ROOT/'registrations/hierarchy-finer-support-v1.json'
    if not reg.exists():
        operation=ROOT/'registrations/operations-finer-support-followup-v1.json'
        if not operation.exists():return []
        lines=['# Does a finer atlas need more support?','',f'[Frozen follow-up sequence]({operation}) · [Scientific design](finer-support-proposal.md) · [Accounting](resource-accounting.md)','',
            'The question, both-dataset roster, inputs and numerical source identities are frozen. Scientific execution is not yet admitted. The durable sequence waits for all current consumers to close, verifies any H20 cache retirement, then checks the entire 33-stage roster against measured charges, full reservations, storage floors and the existing deadline. Scientific quality does not select the roster.','']
        for label,path in [('Cache retirement admission',ROOT/'audits/finer-support-retirement-admission-v1.json'),('Verified cache retirement',ROOT/'retentions/closed-support-charts-v1/complete.json'),('Scientific admission',ROOT/'audits/finer-support-admission-v1.json')]:
            if path.exists():
                v=read(path);state=('admitted' if v['admitted'] else 'unresolved; not admitted') if 'admitted' in v else v['status'];lines += [f"**{label}: {state}.** {v.get('reason','')} [Receipt]({path}).",'']
            else:lines += [f'**{label}: pending.**','']
        failure=ROOT/'jobs/04-retire-closed-support-charts-v1/receipt.json'
        if failure.exists() and read(failure)['status']!='complete':lines += [f'Cache retirement did not complete; dependent science remains unresolved. [Failed attempt]({failure}).','']
        lines += ['Full scientific bounds: 33.811 CPU-core hours, 2.756 GPU-stage hours and 0.398 GiB, plus separately charged preparation and cache retirement. Failed admission records an unresolved comparison; there is no automatic retry or extension.','']
        (DOCS/'finer-support.md').write_text('\n'.join(lines));return []
    r=read(reg);f=r['forecasts'];events=[]
    lines=['# Does a finer atlas need more support?','',f'[Design](finer-support-proposal.md) · [Frozen registration]({reg}) · [Original finer windows](finer-atlas.md) · [Support in 16 windows](local-support.md) · [Window synthesis](window-synthesis.md)','',
        'H24 adds native 3D charts at 262,144 support points behind the existing 64-window partition, in both datasets. The original 65,536-support 2D overview and all window boundaries remain fixed. The completed 16/64-window ×65k/262k-support endpoints form a specific two-by-two comparison. Two atlas versions are newly fitted; the other three cells per dataset are reused exactly.','',
        'Within the new geometry, old 65k versus dense 262k insertion anchors distinguish fitting changes from anchor density. Support and partition also change source graphs, local negative populations, scale and optimizer work; this is not equal compute or a pure parameter-capacity intervention. Native3D is fixed prospectively. No learned sharing across scales, chart-count sweep or draw/seed replication is tested.','',
        f"Full new bounds: {f['new_cpu_core_hours_bound']:.3f} CPU-core hours, {f['new_gpu_stage_hours_bound']:.3f} GPU-stage hours and {f['new_retained_gib_bound']:.3f} GiB. Preparation, failed attempts and dependent work count. [Actual accounting](resource-accounting.md).",'',
        'The same 1,024 exposed families and clean 1M/4M references are used. Full-source truth remains the denominator; cross-window targets are not discarded from quality. Fixed-old1M targets at4M separate competition from changed source neighborhoods. All intervals condition on fixed fits and roles.','']
    retirement=ROOT/'retentions/closed-finer-support-v1/complete.json'
    if retirement.exists():lines += [f'**Artifact availability:** after all H27 full-population and H28 indexing consumers closed, the two full4M projection payloads were retired. Exact first1M reference arrays and every query/alignment member remain under their own identities. Fits, graphs, profiles, costs and per-query evidence remain. This is not a lossless full-cache archive. [Retention ledger]({retirement}) · [Availability details](closed-chart-retirement.md).','']
    if (DOCS/'figures/finer-support-four-million.svg').exists():lines += ['![Support and partition endpoints at four million references](figures/finer-support-four-million.svg)','', 'Lines connect measured endpoints. Absolute intervals do not replace the paired support/partition comparisons below.','']
    if (ROOT/'registrations/hierarchy-finer-exclusion-v1.json').exists():lines += ['[Follow-up diagnostic: retained-target changes versus new boundary exclusions](finer-exclusion.md).','']
    for ds,title in [('openalex','OpenAlex'),('monet','MONET')]:
        out=ROOT/'hierarchy'/ds/'finer-support-v1';lines += ['## '+title,'']
        for pop,label in [('1000000','One million'),('4000000','Four million'),('4000000-fixed1000000','Four million, fixed-old1M targets')]:
            lines += ['### '+label,'','| Atlas / anchors | B15, % | B250, % | B2000, % | Zero B15, % | Coverage, % |','|---|---|---|---|---|---|']
            paths={k:Path(b['path']) for k,b in r['inputs'][ds]['baseline_profiles'][pop].items()};paths.update({f'large64_{v}':out/(pop+'-'+v+'.json') for v in ('fixed','dense')})
            for model in ('small16','small64','large16_fixed','large16_dense','large64_fixed','large64_dense'):
                p=paths[model]
                if not p.exists():lines.append(f'| {model} | Pending or unresolved | — | — | — | — |');continue
                g=read(p)['groups']['all'];a=g['recall_uncertainty']['mean'];lines.append(f"| [{model}]({p}) | {100*a[0]:.3f} | {100*a[1]:.3f} | {100*a[2]:.3f} | {100*g['zero_recovery_fraction'][0]:.3f} | {100*g['coverage_uncertainty']['mean'][0]:.3f} |")
            p=out/(pop+'-contrasts.json')
            if p.exists():
                v=read(p);lines += ['','| Controlled change | B15, pp [95% CI] | B250 | B2000 | Registered guards |','|---|---|---|---|---|']
                for c in v['comparisons']:
                    a=c['groups']['all'];gate=c['registered_utility'];g='Descriptive interaction' if gate is None else ', '.join(k+': '+('passed' if x else 'not passed') for k,x in gate.items());lines.append(f"| {c['name']} | {interval(a,0)} | {interval(a,1)} | {interval(a,2)} | {g} |")
                lines += ['',f"[Full cohorts and unavailable comparisons]({p}); status **{v['scientific_status']}**. A failed guard applies to this tested recipe and population, not the entire technique family.",'']
                if pop=='4000000':
                    chosen=[c for c in v['comparisons'] if c['name'] in ('support_in_64','partition_at_262k','support_partition_interaction')];finding='; '.join(c['name']+' B15 '+interval(c['groups']['all'],0)+' pp; B2000 '+interval(c['groups']['all'],2)+' pp' for c in chosen)
                    events.append((str(p),f"### {title} — support and finer-window interaction\n\n**What did we test?** A fixed64-window3D atlas with262k support, completing the specific16/64-by65k/262k comparison. **What changed?** Fitted support and insertion anchors, separately controlled inside new geometry; overview and window memberships stayed fixed. **What did we learn?** {finding or 'No valid new paired result; the interaction remains unresolved.'} **How certain?** Exact route/coordinate/rank checks and conditional intervals for1,024 exposed families. **What remains unanswered?** Other partitions,2D interaction, learned scale sharing and full-population transfer. **Distinguishing observation:** The support-by-partition contrast and old-anchor control separate a support-sensitive finer-atlas effect from unchanged coverage exclusions. [Evidence]({p}).\n"))
        lines += ['Linked profiles retain absolute uncertainty, all six budgets, query tails, coverage, inverse budgets, source excess, per-window density/collisions and fixed boundary cohorts. Fine64-owner means are descriptive because subgroup counts are small.','']
        p=out/'density-contrasts.json'
        if p.exists():
            v=read(p);lines += ['### Population competition','','| Insertion / change | B15, pp [95% CI] | B250 | B2000 |','|---|---|---|---|']
            for c in v['comparisons']:a=c['paired'];lines.append(f"| {c['variant']} / {c['name']} | {interval(a,0)} | {interval(a,1)} | {interval(a,2)} |")
            lines += ['',f'[Fixed-target monotonicity and complete density contrasts]({p}).','']
        p=out/'movement.json'
        if p.exists() and 'metric_order' in read(p):
            v=read(p);a=v['mean_intervals'];lines += ['### Seams and version movement','','| Quantity | Mean overview RMS [95% CI] |','|---|---|']
            for i,k in enumerate(v['metric_order']):lo,hi=a['ci95_percentile'][i];lines.append(f"| {k} | {a['mean'][i]:.5f} [{lo:.5f}, {hi:.5f}] |")
            lines += ['',f'[Movement tails and exact retained old64 snapshot]({p}). Old/new alignments use the common original65k training rows. These are the same64-chart sibling pairs;16-window sibling pairs differ. Sampled displacement does not prove continuous seams, and version movement differs from unchanged coordinates during arrival.','']
        p=out/'performance.json'
        if p.exists() and 'warm' in read(p):
            v=read(p);lines += ['### Complete new-point cost','',f"Fresh-worker first dense point: {v['cold']['module_entry_to_ready_first_point_seconds']:.3f}s.",'','| Map | Arrivals | Whole request median, ms | Local search/routing median, ms |','|---|---|---|---|']
            for c in v['warm']:
                if c['rows'] in (1,1024):lines.append(f"| {c['model']} | {c['rows']} | {1000*c['summary']['complete_request_seconds']['median']:.3f} | {1000*c['summary']['route_local_lookup_seconds']['median']:.3f} |")
            lines += ['',f'[All ordered timings, stage components and state sizes]({p}). Whole requests include source/PCA, overview lookup, routing and local insertion. Three alternating observations are not latency-tail or causal guarantees. Encoder, static coordinate index, rendering and network are excluded.','']
        failed=[p for p in (ROOT/'jobs').glob('58-finer-support-*-'+ds+'*/receipt.json') if read(p)['status']!='complete']
        if failed:lines += ['Failed attempts remain charged: '+', '.join(f'[{p.parent.name}]({p})' for p in failed)+'.','']
    lines += ['Validity, mechanism, utility and promotion remain separate. No confirmation or promotion is assessed; missing or cost-limited comparisons remain unresolved.','']
    (DOCS/'finer-support.md').write_text('\n'.join(lines));return events
