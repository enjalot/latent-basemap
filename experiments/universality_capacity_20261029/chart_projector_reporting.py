"""Unbound report for learned persistent chart functions."""
from .common import *
from .window_population_reporting import interval


def refresh():
    reg=ROOT/'registrations/hierarchy-dense-chart-projector-v1.json'
    if not reg.exists():return []
    r=read(reg);f=r['forecasts'];events=[]
    lines=['# Can small learned chart functions replace dense insertion work?','',
        f'[Design](amortized-chart-proposal.md) · [Frozen registration]({reg}) · [Teacher support study](local-support.md) · [Window synthesis](window-synthesis.md)','',
        'H21 replaces the local source-anchor lookup and 32 attraction steps with 16 separate 768→128→128→D regression heads. The original 65,536-support 2D overview and its routing remain fixed. Teacher maps use 262,144 support/anchors; 196,608 additional reserved training inputs supply actual teacher insertion targets. Total distinct training exposure is 458,752, so this is not information-matched compression.','',
        'Both dimensions and datasets have one fixed 4,096-update recipe. There are no shared learned parameters across charts or scales. Canonical padded inference and singleton/reorder/duplicate/reload checks distinguish a fixed map function from request-dependent coordinates. Learning the teacher function is evaluated separately from retaining source-neighbor usefulness.','',
        f"Full new bounds: {f['new_cpu_core_hours_bound']:.3f} CPU-core hours, {f['new_gpu_stage_hours_bound']:.3f} GPU-stage hours, {f['new_retained_gib_bound']:.3f} GiB. Failed attempts and teacher target construction count. [Live accounting](resource-accounting.md).",'',
        'Quality uses the same 1,024 exposed families at one million clean references. Prospective preservation guards require the paired 95% lower bounds at B15/B250/B2000 to exceed −0.5 pp and the zero-B15 increase upper bound to be at most 1 pp. These are exploratory utility guards, not promotion.','']
    for ds,title in [('openalex','OpenAlex'),('monet','MONET')]:
        out=ROOT/'hierarchy'/ds/'dense-chart-projector-v1';lines+=['## '+title,'']
        for dim in (2,3):
            p=out/f'fit-d{dim}.json'
            if p.exists():lines += [f'[{dim}D fit, training curve and model]({p}) — complete.','']
            else:lines += [f'{dim}D fit pending or unavailable; see the attempt receipt and execution state.','']
        lines += ['| Map | B15, % | B250, % | B2000, % | Zero B15, % | Coverage, % |','|---|---|---|---|---|---|']
        for dim in (2,3):
            for kind,path in [('teacher',Path(r['inputs'][ds]['baseline_profiles'][f'd{dim}']['path'])),('student',out/f'd{dim}-profile.json')]:
                if not path.exists():lines.append(f'| {dim}D {kind} | Pending or unavailable | — | — | — | — |');continue
                v=read(path);g=v['groups']['all'];a=g['recall_uncertainty']['mean'];lines.append(f"| [{dim}D {kind}]({path}) | {100*a[0]:.3f} | {100*a[1]:.3f} | {100*a[2]:.3f} | {100*g['zero_recovery_fraction'][0]:.3f} | {100*g['coverage_uncertainty']['mean'][0]:.3f} |")
        lines += ['','Linked profiles retain absolute uncertainty, all six budgets, tails, inverse reachability, source excess, coverage, density/collisions, candidate counts and boundary cohorts.','']
        p=out/'contrasts.json'
        if p.exists():
            v=read(p);lines+=['| Controlled change | B15, pp [95% CI] | B250 | B2000 | Registered guards |','|---|---|---|---|---|']
            for c in v['comparisons']:
                a=c['groups']['all'];gate=c['registered_utility'];msg='Descriptive interaction' if gate is None else ', '.join(k+': '+('passed' if x else 'not passed') for k,x in gate.items());lines.append(f"| {c['name']} | {interval(a,0)} | {interval(a,1)} | {interval(a,2)} | {msg} |")
            lines += ['',f'[All paired cohorts, guards and missing cells]({p}). Conditional intervals do not include fit/draw variability or simultaneous inference.','']
            selected=[c for c in v['comparisons'] if c['name'].startswith('amortization')];finding='; '.join(c['name']+' B15 '+interval(c['groups']['all'],0)+' pp, B2000 '+interval(c['groups']['all'],2)+' pp' for c in selected)
            events.append((str(p),f"### {title} — learned dense-chart insertion\n\n**What did we test?** Small independent chart networks against the fixed dense teacher function at one million unseen references. **What changed?** Local placement is learned from additional reserved inputs; overview, routing, targets and candidate visibility stay fixed. **What did we learn?** {finding or 'No valid paired result; missing cells remain unresolved.'} **How certain?** Fixed fits and 1,024 exposed-family conditional intervals, exact map and rank qualifications. **What remains unanswered?** Capacity versus optimization versus smoothing of teacher geometry; full-population performance. **Distinguishing observation:** Training/query teacher-error and source-quality profiles, combined with whole-serving timings, distinguish approximation failure from a useful cost tradeoff. [Evidence]({p}).\n"))
        p=out/'movement.json'
        if p.exists() and 'metric_order' in read(p):
            v=read(p);a=v['mean_intervals'];lines+=['### Seams and teacher fidelity','','| Quantity | Mean [95% CI] |','|---|---|']
            for i,k in enumerate(v['metric_order']):lo,hi=a['ci95_percentile'][i];lines.append(f"| {k} | {a['mean'][i]:.5f} [{lo:.5f}, {hi:.5f}] |")
            lines += ['',f'[Movement tails and unchanged teacher frame transforms]({p}). Distances use overview RMS; normalized native teacher MSE has different units. No alignment was refitted to conceal student error. Sampled sibling disagreement does not establish continuous seams.','']
        p=out/'performance.json'
        if p.exists() and 'warm' in read(p):
            v=read(p);lines+=['### Complete serving cost','',f"Fresh-worker first {v['cold']['model']} point: {v['cold']['module_entry_to_ready_first_point_seconds']:.3f}s. Dense teacher support is loaded after this first student request.",'','| Map | Arrivals | Whole request median, ms | Local operation median, ms |','|---|---|---|---|']
            for c in v['warm']:
                if c['rows'] in (1,1024):lines.append(f"| {c['dimension']}D {c['model']} | {c['rows']} | {1000*c['summary']['complete_request_seconds']['median']:.3f} | {1000*c['summary']['local_prediction_or_insertion_seconds']['median']:.3f} |")
            lines += ['',f'[All ordered timings, components and minimal bundle bytes]({p}). Source/PCA, root lookup and routing remain in the whole request. The root still needs a source index. Three alternating observations describe this host, not latency tails or causal speedups; encoder, static coordinate-neighbor index, rendering and network are excluded.','']
        failed=[p for p in (ROOT/'jobs').glob('53-chart-projector-*-'+ds+'*/receipt.json') if read(p)['status']!='complete']
        if failed:lines += ['Charged failed attempts: '+', '.join(f'[{p.parent.name}]({p})' for p in failed)+'. A missing comparison remains unresolved.','']
    lines += ['Validity, mechanism, utility and promotion remain separate. A failed preservation guard applies to this capacity/objective/horizon and population, not to all learned local charts. No confirmation or promotion is assessed.','']
    (DOCS/'chart-projector.md').write_text('\n'.join(lines));return events
