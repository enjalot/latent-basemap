"""Display every audited candidate-expansion and source-truth-change component."""
import os
from pathlib import Path
import time
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from threadpoolctl import threadpool_limits
from common import H, now, read, sha, write
from audit_validation_preparation import Audit, rows, close


def run():
    tick = time.monotonic(); out = Path(os.environ['TRANSFER_OUT']); a = Audit()
    audit, ar = a.stage('blend-population-decomposition-audit-v1')
    a.bind(audit/'bindings.json', ar['bindings_sha256'])
    for p, digest in read(audit/'bindings.json').items(): a.bind(p, digest)
    root, source = a.stage('blend-population-decomposition-v1'); intent = read(root/'intent.json')
    data = rows(root/'all-case-effect-components.csv'); assert len(data) == 256
    fields = ['candidate_expansion_component_pp', 'truth_change_component_pp']
    colors = ['#277da8', '#dd9b32']; files = []
    labels = ['MONET CLIP', 'MONET DINO', 'OpenAlex', 'Jina Fineweb']
    for d in [2, 3]:
        for control in intent['arms'][:2]:
            fig, axs = plt.subplots(4, 4, figsize=(18, 12), sharey=True)
            for i, arm in enumerate(intent['arms'][2:]):
                for j, budget in enumerate(intent['budgets']):
                    ax = axs[i, j]
                    for y, name in enumerate(intent['panels']):
                        found = [r for r in data if r['representation'] == name and int(r['dimension']) == d
                            and r['candidate'] == arm and r['control'] == control and int(r['budget']) == budget]
                        assert len(found) == 1; row = found[0]; values = [float(row[f]) for f in fields]
                        close(sum(values), float(row['total_population_change_pp']))
                        positive, negative = 0., 0.
                        for value, color in zip(values, colors):
                            left = positive if value >= 0 else negative
                            ax.barh(y, value, left=left, color=color, height=.6)
                            if value >= 0: positive += value
                            else: negative += value
                        ax.plot(float(row['total_population_change_pp']), y, 'ko', markersize=3)
                    same = [[float(r[f]) for f in fields] for r in data if int(r['budget']) == budget]
                    lo = min(sum(min(0, v) for v in x) for x in same); hi = max(sum(max(0, v) for v in x) for x in same)
                    span = max(hi-lo, 1); ax.set_xlim(lo-.07*span, hi+.07*span)
                    ax.axvline(0, color='#555', lw=.7); ax.set_yticks(range(4), labels, fontsize=8)
                    ax.grid(axis='x', alpha=.15); ax.set_axisbelow(True)
                    ax.set_title(f'Local fraction {arm.removeprefix("local_fraction")} / B{budget:,}', fontsize=10)
                    if i == 3: ax.set_xlabel('Change in blend−control effect (pp)', fontsize=9)
            axs[0, 0].invert_yaxis()
            handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in colors]+[plt.Line2D([], [], marker='o', color='black', linestyle='None')]
            fig.legend(handles, ['Add candidates, hold old truth fixed', 'Change truth at fixed1M candidates', 'Total reference-population interaction'],
                loc='lower center', bbox_to_anchor=(.5, .068), ncol=3, fontsize=9)
            fig.suptitle(f'{d}D: why reference expansion changes each blend versus {control}', fontsize=15)
            footer = fig.text(.015, .012,
                'Same2,048 exposed query families, fits and query coordinates. Add references262K→1M, holding old weighted source15 truth fixed; then change truth.\n'
                'Bars decompose the CHANGE in blend−control recall, not the final recall effect. Individual-map fixed-truth recall cannot increase when candidates are added.\n'
                'This ordered counterfactual decomposition is descriptive and path-dependent; it does not identify an optimizer cause or select a recipe.', fontsize=9)
            fig.tight_layout(rect=[0, .13, 1, .95]); fig.canvas.draw()
            box = footer.get_window_extent(fig.canvas.get_renderer()); assert box.x0 >= 0 and box.x1 < fig.bbox.width
            filename = f'population-components-{d}d-{control}'
            for ext in ['png', 'svg']: fig.savefig(out/(filename+'.'+ext), dpi=150); files.append(filename+'.'+ext)
            plt.close(fig)
    write(out/'bindings.json', a.bindings)
    write(out/'summary.json', {'status': 'complete', 'utc': now(), 'seconds': time.monotonic()-tick,
        'source_stage': root.name, 'source_summary_sha256': sha(root/'summary.json'), 'source_audit_sha256': sha(audit/'summary.json'),
        'effect_rows': len(data), 'figures': [f for f in files if f.endswith('.png')], 'verified_bindings': len(a.bindings),
        'bindings_sha256': sha(out/'bindings.json'), 'files': {f: sha(out/f) for f in files},
        'fresh_roles_closed': True, 'scope': 'All fractions, budgets, cases and controls; display-only report of the audited ordered decomposition.'})


if __name__ == '__main__':
    with threadpool_limits(limits=2): run()
