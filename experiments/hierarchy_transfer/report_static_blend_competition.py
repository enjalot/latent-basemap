"""Plot every audited ownership contribution; do not select a blend or infer effects."""
import os
from pathlib import Path
import time
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from threadpoolctl import threadpool_limits
from common import H, now, read, sha, write
from audit_validation_preparation import Audit, rows, close


def run():
    tick = time.monotonic(); out = Path(os.environ['TRANSFER_OUT']); a = Audit()
    audit, audit_summary = a.stage('static-blend-competition-audit-v1')
    a.bind(audit/'bindings.json', audit_summary['bindings_sha256'])
    for p, digest in read(audit/'bindings.json').items(): a.bind(p, digest)
    root, source = a.stage('static-blend-competition-v1')
    intent = read(root/'intent.json'); data = rows(root/'all-case-contrasts.csv')
    assert len(data) == 512 and source['map_cases'] == 96
    fields = ['own_restricted_contribution_pp', 'foreign_displacement_contribution_pp', 'other_truth_contribution_pp']
    colors = ['#277da8', '#dd9b32', '#8e67ae']; files = []; panels = intent['panels']
    labels = ['MONET CLIP', 'MONET DINO', 'OpenAlex', 'Jina Fineweb', 'Jina Pile',
              'MiniLM Wikipedia', 'Paired Jina', 'Paired Qwen']
    for dimension in [2, 3]:
        for control in intent['arms'][:2]:
            fig, axs = plt.subplots(4, 4, figsize=(18, 16), sharey=True)
            for i, arm in enumerate(intent['arms'][2:]):
                for j, budget in enumerate(intent['budgets']):
                    ax = axs[i, j]
                    for y, name in enumerate(panels):
                        found = [r for r in data if r['representation'] == name and int(r['dimension']) == dimension
                            and r['candidate'] == arm and r['control'] == control and int(r['budget']) == budget]
                        assert len(found) == 1; row = found[0]; values = [float(row[f]) for f in fields]
                        close(sum(values), float(row['global_delta_pp']))
                        positive, negative = 0., 0.
                        for value, color in zip(values, colors):
                            left = positive if value >= 0 else negative
                            ax.barh(y, value, left=left, color=color, height=.65)
                            if value >= 0: positive += value
                            else: negative += value
                        ax.plot(float(row['global_delta_pp']), y, 'ko', markersize=3)
                    # One budget-specific axis scale across every fraction,
                    # dimension and control, including opposing contributions.
                    same_budget = [[float(r[f]) for f in fields] for r in data if int(r['budget']) == budget]
                    lo = min(sum(min(0, x) for x in v) for v in same_budget)
                    hi = max(sum(max(0, x) for x in v) for v in same_budget)
                    span = max(hi-lo, 1); ax.set_xlim(lo-.07*span, hi+.07*span)
                    ax.axvline(0, color='#555', lw=.7); ax.set_yticks(range(8), labels, fontsize=8)
                    ax.grid(axis='x', alpha=.15); ax.set_axisbelow(True)
                    ax.set_title(f'Local fraction {arm.removeprefix("local_fraction")} / B{budget:,}', fontsize=10)
                    if i == 3: ax.set_xlabel('Contribution to recall difference (pp)', fontsize=9)
            axs[0, 0].invert_yaxis()
            handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in colors]+[plt.Line2D([], [], marker='o', color='black', linestyle='None')]
            fig.legend(handles, ['Within-owner ranking', 'Other-owner displacement', 'Outside-owner true-neighbor recovery', 'Net recall difference'],
                       loc='lower center', bbox_to_anchor=(.5, .057), ncol=4, fontsize=9)
            fig.suptitle(f'{dimension}D static blends minus {control}: signed rank contributions', fontsize=16)
            footer = fig.text(.015, .012,
                'All 2,048 exposed query families; 262,144 references. Parent263 ownership is fixed across maps. Weighted source15 denominator is unchanged.\n'
                'Owner-only retrieval removes other-owner candidates without changing coordinates. Contributions can cancel; they are not causal effect shares.\n'
                'Descriptive decomposition only: no new confidence intervals or selected blend. Within-owner ranking combines fit, projection and geometry.', fontsize=9)
            fig.tight_layout(rect=[0, .10, 1, .96]); fig.canvas.draw()
            box = footer.get_window_extent(fig.canvas.get_renderer()); assert box.x1 < fig.bbox.width
            filename = f'competition-contributions-{dimension}d-{control}'
            for ext in ['png', 'svg']: fig.savefig(out/(filename+'.'+ext), dpi=150); files.append(filename+'.'+ext)
            plt.close(fig)
    write(out/'bindings.json', a.bindings)
    write(out/'summary.json', {'status': 'complete', 'utc': now(), 'seconds': time.monotonic()-tick,
        'source_stage': root.name, 'source_summary_sha256': sha(root/'summary.json'),
        'source_audit_sha256': sha(audit/'summary.json'), 'case_contrasts': len(data),
        'figures': [f for f in files if f.endswith('.png')], 'verified_bindings': len(a.bindings),
        'bindings_sha256': sha(out/'bindings.json'), 'files': {f: sha(out/f) for f in files},
        'fresh_roles_closed': True, 'scope': 'Display-only report of every audited case contrast, all four fractions/budgets and both flat controls. No inference or recipe selection.'})


if __name__ == '__main__':
    with threadpool_limits(limits=2): run()
