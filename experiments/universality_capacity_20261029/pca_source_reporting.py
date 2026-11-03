"""Unbound original-DINO target sensitivity report."""
from .common import *
from .window_population_reporting import interval


def refresh():
    reg=ROOT/'registrations/monet-original-source-v1.json'
    if not reg.exists():return []
    r=read(reg);f=r['forecasts'];out=ROOT/'hierarchy/monet/original-source-v1';events=[];lines=['# Does PCA change the apparent fidelity of the image maps?','',
        f'[Scientific plan](pca-source-proposal.md) · [Frozen registration]({reg}) · [Finer atlas](finer-atlas.md) · [Resource accounting](resource-accounting.md)','',
        'This bounded MONET diagnostic fulfills the original plan’s request to inspect original DINO-1536 neighbors alongside frozen PCA-768 neighbors. It changes the source targets used for evaluation; every map, routing rule and placement remains fixed. Both representations are embedding-fidelity targets, not semantic ground truth.','',
        'Exactly1,024 exposed density families and1,024 calibration queries, with the same clean1M/4M reference prefixes. The map roster is the native2D overview and local2D/3D attraction maps under16/64 owners. Missing fine-chart results do not block the other maps. No encoder/PCA/model refitting, new data, confirmation or replication.','',
        f"Full new bounds: {f['new_cpu_core_hours_bound']:.3f} CPU-core hours, {f['new_gpu_stage_hours_bound']:.3f} GPU-stage hours and {f['new_retained_gib_bound']:.3f} GiB. All storage reservations plus closeout at admission: {f['prospective_storage_with_all_reservations_and_closeout_gib']:.3f}/6 GiB.",'']
    for n in (1000000,4000000):
        lines += [f'## {n:,} current references',''];p=out/f'{n}-source.json'
        if p.exists():
            v=read(p);a=v['common_mass_development'];lo,hi=a['ci95_percentile'][0];lines += [f"Shared fractional source15 target mass: **{100*a['mean'][0]:.3f}%** [95% conditional interval {100*lo:.3f}, {100*hi:.3f}]. [Source construction, audit witnesses and full distribution]({p}).",'',
                'This quantifies nearest-neighbor change. It does not prove irrecoverable information loss or establish an upper bound on every map trained from PCA inputs.','']
        else:
            cost=out/f'{n}-source-cost.json'
            if cost.exists() and read(cost)['status']=='resource_limited':
                v=read(cost);lines += [f"Original-source construction stopped at its registered cost gate: forecast {v['forecast_remaining_seconds']:.1f}s against a {v['bound_seconds']}s stage bound, less elapsed preparation. No full-population raw targets or map comparisons were obtained. This is unresolved, not a scientific rejection. [Cost evidence]({cost}).",'']
            else:lines += ['Original-source targets are pending or unavailable; no representation conclusion yet.','']
        lines += ['| Frozen map / target space | B15, % | B250, % | B2000, % | Zero B15, % | Coverage, % |','|---|---|---|---|---|---|']
        for model in r['maps']:
            for rep,path in [('PCA768',Path(r['maps'][model]['pca_profiles'][str(n)])),('DINO1536',out/f'{n}-{model}.json')]:
                if not path.exists():lines.append(f'| {model} / {rep} | Pending or unavailable | — | — | — | — |');continue
                v=read(path);g=v['groups']['all'];a=g['recall_uncertainty']['mean'];lines.append(f"| [{model} / {rep}]({path}) | {100*a[0]:.3f} | {100*a[1]:.3f} | {100*a[2]:.3f} | {100*g['zero_recovery_fraction'][0]:.3f} | {100*g['coverage_uncertainty']['mean'][0]:.3f} |")
        lines += ['','Full profiles retain absolute uncertainty, all six budgets, tails, coverage/exclusion, inverse budgets, source excess and density. Source-excess magnitudes use different spaces and should not be subtracted.',''];p=out/f'{n}-contrasts.json'
        if p.exists():
            v=read(p);lines += ['| Controlled change | B15, pp [95% CI] | B250 | B2000 |','|---|---|---|---|']
            for c in v['comparisons']:lines.append(f"| {c['name']} | {interval(c['paired'],0)} | {interval(c['paired'],1)} | {interval(c['paired'],2)} |")
            lines += ['',f"[All paired effects and unavailable cells]({p}); scientific status: {v['scientific_status']}. Source-target changes are descriptive sensitivity effects; original utility margins apply only to within-space map comparisons.",'']
            chosen=[c for c in v['comparisons'] if c['name'] in ('raw_dimension_owner16','raw_dimension_owner64','raw_partition_d2','raw_partition_d3')];finding='; '.join(c['name']+' B15 '+interval(c['paired'],0)+'pp, B2000 '+interval(c['paired'],2)+'pp' for c in chosen)
            events.append((str(p),f"### MONET — original embedding targets at {n:,} references\n\n**What did we test?** Unchanged overview/local maps against originalDINO1536 targets, alongside exact inheritedPCA768 profiles. **What changed?** Evaluation target definition only. **What did we learn?** {finding or 'No completed principal contrast; inspect missing cells.'} **How certain?** Qualified source identities, exhaustive source/map ranks with independent witnesses, and conditional intervals for1,024 exposed families/fixed maps. **What remains unanswered?** Semantic usefulness, global neural-map sensitivity, raw fixed-old-target crowding, and whether alternate preprocessing helps learning. **Distinguishing observation:** Target-space difference-of-differences shows whether dimension/partition benefits depend on the evaluation representation; a new preprocessing fit would require a separate experiment. [Evidence]({p}).\n"))
    lines += ['Current targets are used at both population sizes. This diagnostic does not isolate raw-target crowding because it omits a fixed-old-target density comparison. No promotion or confirmation is assessed.','']
    (DOCS/'pca-source.md').write_text('\n'.join(lines));return events
