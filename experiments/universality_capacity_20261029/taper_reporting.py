"""Living question report for the fixed shared-frame seam taper."""
from .common import *


def interval(value, index, scale=100):
    lo, hi = value['ci95_percentile'][index]
    return f"{scale*value['mean'][index]:+.3f} [{scale*lo:+.3f}, {scale*hi:+.3f}]"


def refresh():
    registration = ROOT/'registrations/hierarchy-seam-taper-v1.json'
    if not registration.exists():
        return []
    r = read(registration); f = r['forecast']; events = []; trajectories = []
    lines = ['# Can fixed local charts agree at their seams?', '',
        f'[Frozen experiment]({registration}) · [Overview-window controls](overview-charts.md) · [Earlier seam evidence](seam-report.md) · [Resources](resource-accounting.md)', '',
        'We keep the overview, 16 windows, training support, local layouts and training-only similarity alignments fixed. A single registered taper pulls an aligned local coordinate toward the overview near a window boundary. Its weight is the smallest ancestor split distance, measured in training standard deviations, divided by 0.1 and clipped to [0, 1]. The width was fixed before outcomes. There is no parameter sweep.', '',
        'Each new point receives its own coordinate from the frozen map. Other arrivals cannot move it. Adopting the taper is a new map version and can move points relative to the previous version. We evaluate both all-reference ranking in the explicit shared frame and ranking restricted to the point’s original overview window. Full source-neighbor mass remains in the denominator.', '',
        'The geometric mechanism has a cost: suppressing a local displacement can reduce a boundary jump, but also erase useful detail or create crowding. Same-point agreement with the overview improves algebraically; that fact alone is not evidence of utility. We therefore measure heldout ranking and sampled source paths separately.', '',
        f"Initial larger-follow-up bounds: {f['new_cpu_core_hours_bound']:.3f} CPU-core hours, {f['new_gpu_stage_hours_bound']:.3f} GPU-stage hours and {f['new_disk_gib_bound']:.2f} GiB. Failed attempts and evaluation count. [Job costs](resource-accounting.md).", '']
    for ds in ('openalex', 'monet'):
        folder = ROOT/'hierarchy'/ds/'seam-taper-v1'
        lines += ['## '+ds, '', '| Population / coordinate rule | B15 recovery | B250 | B2000 | Zero at B15 | Evidence |',
                  '|---|---|---|---|---|---|']
        for pop in ('65536', '262144', '262144-fixed65536'):
            for model in ('aligned_all', 'tapered_all', 'aligned_window', 'tapered_window'):
                p = folder/(pop+'-'+model+'.json')
                if not p.exists():
                    continue
                s = read(p)['groups']['all']; means = s['recall_uncertainty']['mean']
                lines.append(f"| {pop} / {model} | {100*means[0]:.3f}% | {100*means[1]:.3f}% | {100*means[2]:.3f}% | {100*s['zero_recovery_fraction'][0]:.3f}% | [Full profile]({p}) |")
        lines += ['', '| Population / contrast | B15 change, pp [95% CI] | B250 | B2000 | Evidence |', '|---|---|---|---|---|']
        for pop in ('65536', '262144', '262144-fixed65536'):
            p = folder/(pop+'-contrasts.json')
            if not p.exists():
                continue
            for pair in read(p)['comparisons']:
                c = pair['paired']; name = pair['name']
                lines.append(f'| {pop} / {name} | {interval(c,0)} | {interval(c,1)} | {interval(c,2)} | [Paired evidence]({p}) |')
                if pop == '262144' and name in ('taper_global', 'taper_window'):
                    events.append((str(p)+':'+name,
                        f"### {ds} — fixed seam taper, {name}\n\n**What did we test?** A fixed boundary taper on the existing aligned local charts at 262,144 clean unseen references. **What changed?** Coordinate residuals near overview-window boundaries; support, fits, targets and candidate policy stay fixed within this contrast. **What did we learn?** B15 changes {interval(c,0)}pp, B250 {interval(c,1)}pp and B2000 {interval(c,2)}pp. **How certain?** Paired conditional intervals for 4,096 exposed query families, not fit or draw uncertainty. **Unanswered:** Whether the path improvement justifies the measured loss of detail. **Distinguishing observation:** Boundary-path jumps and within-window movement, together with the all-reference versus restricted-candidate controls. [Evidence]({p}).\n"))
        p = folder/'trajectory.json'
        if p.exists():
            v = read(p); trajectories.append((ds, v)); c = v['max_step_jump']; delta = v['taper_minus_aligned_max_jump']
            lines += ['', f"The fixed training-endpoint roster contains 64 paths with 65 normalized source-interpolation samples each. {v['paths_crossing_any']} paths cross at least one window; all 64 remain in the primary comparison.", '',
                '| Coordinates | Mean maximum sampled step / overview RMS [95% CI] | Median maximum sampled step |', '|---|---|---|']
            for i, name in enumerate(v['coordinate_order']):
                lines.append(f"| {name} | {interval(c,i,1)} | {v['max_jump_quantiles'][i][1]:.4f} |")
            lines += ['', f"Taper minus aligned-local maximum sampled jump: **{interval(delta,0,1)} overview RMS**. [Path identities, crossings, within-window steps and tails]({p}). The overview’s own anchor interpolation can jump. These synthetic paths do not establish perceptual tolerance, continuous-path bounds or behavior on all natural trajectories.", '']
            events.append((str(p)+':interpretation-v1',
                f"### {ds} — sampled seam paths\n\n**What did we test?** 64 training-only paths, each with 65 normalized source-interpolation samples. **What changed?** The fixed taper applied to aligned local coordinates. **What did we learn?** Mean maximum sampled jump changes {interval(delta,0,1)} overview RMS; {v['paths_crossing_any']}/64 paths cross a window, with all paths retained. **How certain?** Conditional intervals cluster paths sharing endpoint families. **Unanswered:** Natural interaction trajectories, perceptual acceptability and jumps between samples. **Distinguishing observation:** A constraint that reduces measured crossings without the heldout ranking loss would improve this tradeoff; smaller root residual alone would not. [Evidence]({p}).\n"))
        for name, description in [('movement', 'Map-version displacement and boundary cohorts'), ('density-contrasts', 'Fixed-target crowding versus target change')]:
            p = folder/(name+'.json')
            if p.exists():
                lines += [f'[{description}]({p}).', '']
    if trajectories:
        import numpy as np
        import matplotlib; matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, len(trajectories), figsize=(10, 3.5), squeeze=False)
        for ax, (ds, value) in zip(axes[0], trajectories):
            a = np.load(checked(value['per_path'])); maxima = a['jumps'].max(2)
            for i, name in enumerate(value['coordinate_order']):
                ax.step(np.sort(maxima[i]), np.arange(1,65)/64, where='post', label=name)
            ax.set_title(ds+' / 64 registered paths'); ax.set_xlabel('Maximum sampled step / overview RMS')
            ax.set_ylabel('Fraction of paths'); ax.grid(alpha=.2); ax.legend(fontsize=8)
        fig.tight_layout(); path = DOCS/'figures/seam-taper-paths.svg'; path.parent.mkdir(exist_ok=True); fig.savefig(path); plt.close(fig)
        lines += ['![Distribution of maximum sampled path jumps](figures/seam-taper-paths.svg)', '']
    lines += ['## Interpretation', '',
        '**Validity:** Frozen roles and geometry, qualified rowwise taper, exact rank/tie handling, full source-mass accounting, and tested order/reload independence. Source interpolation is a synthetic diagnostic using existing training endpoints.', '',
        '**Mechanism:** The taper suppresses boundary residuals. Sampled transitions test an observable consequence; coordinate shrinkage alone follows from the definition. The aligned-frame arithmetic control and candidate-filter contrasts separate rounding and exclusion from taper effects.', '',
        '**Utility:** Both datasets show smaller mean maximum sampled jumps and worse heldout ranking under the tested taper. This is a demonstrated seam/detail tradeoff, not a successful seam solution. The whole distribution matters: in MONET the median maximum sampled jump rises from 0.0256 to 0.0920 overview RMS even as the mean falls; fewer than half its paths cross a window. Tapering adds within-window motion on some previously quieter paths. Keep boundary/interior cohorts, zeros, tails, source excess, density and version drift visible through the linked profiles. Post-placement arithmetic costs and source-path lookup costs are scoped measurements, not full serving latency.', '',
        '**Promotion:** Not assessed. There is no registered perceptual acceptance threshold. The result does not reject local layouts, shared frames or other seam constraints. Shared-overlap fitting and training-time seam constraints remain distinct untested mechanisms.']
    (DOCS/'seam-taper.md').write_text('\n'.join(lines)+'\n')
    return events
