"""Every frozen common-reference comparison, including losses and uncertainty."""
import os
from pathlib import Path
import time
import numpy as np
from common import H, guard, read, write, sha, now
from audit_final_fresh_campaign import Audit
from depth_retained_math import PREFIX, PAIRS, BUDGETS, bytes_guard
from report_depth_resolution import rows

LABELS = {'policy16':'16 + parent', 'policy64':'64 + parent', 'policy_three':'64 + 16 + parent',
          'overlap_policy':'Overlap64 + parent', 'overlap_three':'Overlap64 + 16 + parent',
          'flat563':'Flat563', 'retained_incumbent':'Retained OpenAlex', 'fine64':'Exclusive64',
          'fine16':'Exclusive16', 'overlap':'Targeted overlap'}


def run():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    tick = time.monotonic(); out = Path(os.environ['TRANSFER_OUT']); a = Audit()
    root, summary, _ = a.stage(PREFIX+'audit-v1'); data = rows(root/'all-contrasts.csv'); assert len(data) == 64
    a.bind(H/(PREFIX+'intent-v1.json')); figures = {}; displayed = []

    def save(fig, stem):
        for extension in ['png', 'svg']:
            path = out/(stem+'.'+extension); fig.savefig(path, dpi=150); figures[path.name] = sha(path)
        plt.close(fig)

    for panel, pairs in [('retained', PAIRS[:6]), ('mechanism', PAIRS[6:])]:
        guard(); fig, axes = plt.subplots(len(pairs), 4, figsize=(17, 2*len(pairs)+1.2), squeeze=False)
        for i, (candidate, control) in enumerate(pairs):
            for j, budget in enumerate(BUDGETS):
                ax = axes[i, j]
                chosen = [r for r in data if r['candidate'] == candidate and r['control'] == control and int(r['budget']) == budget]
                lookup = {int(r['dimension']):r for r in chosen}; assert set(lookup) == {2, 3}
                for y, dimension in enumerate([2, 3]):
                    row = lookup[dimension]; lo, hi = float(row['CI_low_pp']), float(row['CI_high_pp'])
                    colour = '#176b61' if lo > 0 else '#ad4c3c' if hi < 0 else '#747d89'
                    ax.plot([lo, hi], [y, y], color=colour, lw=1.2); ax.scatter([float(row['delta_pp'])], [y], s=18, color=colour)
                    displayed.append(row)
                ax.axvline(0, color='#333', lw=.6); ax.set_ylim(1.5, -.5)
                ax.set_yticks([0, 1], ['2D', '3D'] if j == 0 else [], fontsize=8)
                ax.set_title(f'{LABELS[candidate]} − {LABELS[control]}\nB{budget:,}', fontsize=9)
                ax.set_xlabel('Recall difference, pp', fontsize=8); ax.tick_params(axis='x', labelsize=8); ax.grid(axis='x', alpha=.15)
        fig.suptitle('OpenAlex | 217,782 common references | 2,048 exposed query families\n'
                     'Original32-contrast family intervals per dimension. All frozen recipes shown; no new selection.\n'
                     'Retained controls have different, incompletely known historical work.', fontsize=11)
        fig.tight_layout(rect=[0, 0, 1, .90 if panel == 'retained' else .80]); save(fig, 'depth-retained-'+panel)
    identity = lambda r:(r['dimension'], r['candidate'], r['control'], r['budget'])
    assert len(displayed) == 64 and sorted(map(identity, displayed)) == sorted(map(identity, data))
    components = rows(root/'competition-components.csv'); fig, axes = plt.subplots(1, 4, figsize=(17, 4), squeeze=False)
    for j, budget in enumerate(BUDGETS):
        ax = axes[0, j]
        for y, dimension in enumerate([2, 3]):
            row = next(r for r in components if int(r['dimension']) == dimension and int(r['budget']) == budget)
            loss, recovery, net = [float(row[k]) for k in ['competition_delta_pp', 'newly_eligible_truth_recovery_pp', 'net_delta_pp']]
            assert abs(loss+recovery-net) < 1e-10
            ax.barh(y, loss, height=.45, color='#ad4c3c', label='Old-truth competition' if y == 0 else None)
            ax.barh(y, recovery, height=.45, color='#5a9e87', label='Newly eligible truth recovered' if y == 0 else None)
            ax.scatter([net], [y], c='#222', marker='d', s=20, label='Net change' if y == 0 else None)
        ax.set_ylim(1.5, -.5); ax.set_yticks([0, 1], ['2D', '3D'] if j == 0 else [])
        ax.axvline(0, color='#333', lw=.7); ax.set_title(f'B{budget:,}'); ax.set_xlabel('Overlap − exclusive64, pp')
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', ncol=3, bbox_to_anchor=(.55, .84))
    fig.suptitle('Common-reference accounting | fixed primary and query coordinates\n'
                 'Descriptive means, original global15 denominator; no shuffled comparison on this subset.', fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, .73]); save(fig, 'depth-retained-competition')
    transitions = rows(root/'all-transitions.csv'); policies = ['policy16', 'policy64', 'policy_three', 'overlap_policy', 'overlap_three']
    fig, axes = plt.subplots(1, 5, figsize=(19, 4), squeeze=False)
    ceiling = max(5., max(100*float(r['query_loss_fraction']) for r in transitions))
    for j, policy in enumerate(policies):
        ax = axes[0, j]; values = np.zeros((2, 3))
        for i, dimension in enumerate([2, 3]):
            for b, budget in enumerate(BUDGETS[:-1]):
                row = next(r for r in transitions if int(r['dimension']) == dimension and r['policy'] == policy and int(r['from_budget']) == budget)
                values[i, b] = 100*float(row['query_loss_fraction'])
                ax.text(b, i, f"{values[i, b]:.2f}%\n{float(row['delta_pp']):+.2f} pp", ha='center', va='center', fontsize=8)
        ax.imshow(values, cmap='YlOrRd', vmin=0, vmax=ceiling, aspect='auto')
        ax.set_yticks([0, 1], ['2D', '3D'] if j == 0 else []); ax.set_xticks([0, 1, 2], ['15 → 250', '250 → 2K', '2K → 16K'], fontsize=8)
        ax.set_title(LABELS[policy], fontsize=10)
    fig.suptitle('Discrete transitions | cell = fraction losing recall, then mean recall change\n'
                 'Same query coordinates as main depth; no claim about continuous zoom.', fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, .82]); save(fig, 'depth-retained-transitions')
    write(out/'figure-source-rows.json', displayed); write(out/'bindings.json', a.bindings)
    write(out/'summary.json', dict(status='complete', utc=now(), seconds=time.monotonic()-tick, original_contrasts=64,
                                   component_rows=len(components), transition_rows=len(transitions), figures=figures,
                                   files={'figure-source-rows.json':sha(out/'figure-source-rows.json')},
                                   bindings_sha256=sha(out/'bindings.json'), verified_bindings=len(a.bindings), artifact_bytes=bytes_guard(),
                                   all_frozen_candidates_displayed=True, new_inference_or_selection=False,
                                   scope='Complete original exploratory contrasts and descriptive accounting. Both dimensions audited; visual review still required.'))


if __name__ == '__main__': run()
