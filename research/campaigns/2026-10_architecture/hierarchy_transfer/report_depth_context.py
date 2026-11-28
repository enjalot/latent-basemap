"""Complete secondary-view contrasts, competition accounting and transitions."""
import os
from pathlib import Path
import time
import numpy as np
from common import H, guard, read, write, sha, now
from audit_final_fresh_campaign import Audit
from depth_context_math import PREFIX, BUDGETS, PAIRS, bytes_guard
from report_depth_resolution import NAMES, rows

LABELS = {'target':'Targeted overlap', 'shuffled':'Count-matched shuffle', 'exclusive64':'Exclusive64',
          'fine16':'Exclusive16', 'target_policy':'Overlap64 + parent', 'target_three':'Overlap64 + 16 + parent',
          'flat413':'Flat413', 'flat563':'Flat563'}


def run():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    tick = time.monotonic(); out = Path(os.environ['TRANSFER_OUT']); a = Audit()
    root, summary, _ = a.stage(PREFIX+'audit-v1'); data = rows(root/'all-contrasts.csv')
    intent = read(H/(PREFIX+'intent-v1.json')); a.bind(H/(PREFIX+'intent-v1.json')); assert len(data) == 192
    cases = [(n, d) for n in intent['panels'] for d in intent['dimensions']]; figures = {}; displayed = []

    def save(fig, stem):
        for extension in ['png', 'svg']:
            path = out/(stem+'.'+extension); fig.savefig(path, dpi=150); figures[path.name] = sha(path)
        plt.close(fig)

    for panel, pairs in [('mechanism', PAIRS[:4]), ('policy', PAIRS[4:])]:
        guard(); fig, axes = plt.subplots(len(pairs), 4, figsize=(18, len(pairs)*2.8), squeeze=False)
        for i, (candidate, control) in enumerate(pairs):
            for j, budget in enumerate(BUDGETS):
                ax = axes[i, j]
                chosen = [r for r in data if r['candidate'] == candidate and r['control'] == control and int(r['budget']) == budget]
                lookup = {(r['representation'], int(r['dimension'])): r for r in chosen}; assert set(lookup) == set(cases)
                for y, case in enumerate(cases):
                    row = lookup[case]; lo, hi = float(row['CI_low_pp']), float(row['CI_high_pp'])
                    colour = '#176b61' if lo > 0 else '#ad4c3c' if hi < 0 else '#747d89'
                    ax.plot([lo, hi], [y, y], color=colour, lw=1.1); ax.scatter([float(row['delta_pp'])], [y], s=12, color=colour)
                    displayed.append(row)
                ax.axvline(0, color='#333', lw=.6); ax.set_ylim(7.5, -.5)
                ax.set_yticks(range(8), [NAMES[n]+f' {d}D' for n, d in cases] if j == 0 else [], fontsize=7)
                ax.set_title(f'{LABELS[candidate]} − {LABELS[control]}\nB{budget:,}', fontsize=8)
                ax.set_xlabel('Recall difference, pp', fontsize=7); ax.tick_params(axis='x', labelsize=7); ax.grid(axis='x', alpha=.15)
        fig.suptitle('Secondary reference views | fixed64 fits | 262,144 references | exposed development queries\n'
                     'Original24-contrast family intervals per case; colour is relative to zero, not recipe acceptance\n'
                     'Same query and primary positions. Shuffle preserves copied IDs and every primary-to-secondary count.', fontsize=10)
        fig.tight_layout(rect=[0, 0, 1, .92 if panel == 'policy' else .95]); save(fig, 'depth-context-'+panel)
    identity = lambda r: (r['representation'], r['dimension'], r['candidate'], r['control'], r['budget'])
    assert len(displayed) == 192 and sorted(map(identity, displayed)) == sorted(map(identity, data))
    components = rows(root/'competition-components.csv')
    fig, axes = plt.subplots(2, 4, figsize=(18, 9), squeeze=False)
    for i, arm in enumerate(['target', 'shuffled']):
        for j, budget in enumerate(BUDGETS):
            ax = axes[i, j]
            for y, (name, dimension) in enumerate(cases):
                row = next(r for r in components if r['representation'] == name and int(r['dimension']) == dimension and r['arm'] == arm and int(r['budget']) == budget)
                loss, recovery, net = [float(row[k]) for k in ['competition_delta_pp', 'newly_eligible_truth_recovery_pp', 'net_delta_pp']]
                assert abs(loss+recovery-net) < 1e-10
                ax.barh(y, loss, height=.5, color='#ad4c3c', label='Old-truth competition' if y == 0 else None)
                ax.barh(y, recovery, height=.5, color='#5a9e87', label='Newly eligible truth recovered' if y == 0 else None)
                ax.scatter([net], [y], c='#222', marker='d', s=18, label='Net change' if y == 0 else None)
            ax.axvline(0, color='#333', lw=.7); ax.set_ylim(7.5, -.5)
            ax.set_yticks(range(8), [NAMES[n]+f' {d}D' for n, d in cases] if j == 0 else [], fontsize=8)
            ax.set_title(LABELS[arm]+f' | B{budget:,}', fontsize=9); ax.set_xlabel('Recall change versus exclusive64, pp', fontsize=8)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', ncol=3, bbox_to_anchor=(.57, .94))
    fig.suptitle('Fixed-coordinate accounting: old-truth competition + newly eligible truth recovery = net change\n'
                 'All64 arm/case/budget cells. Descriptive means, not additional interval families. Global15 denominator unchanged.', fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, .89]); save(fig, 'depth-context-competition')
    transition_rows = rows(root/'all-transitions.csv'); fig, axes = plt.subplots(1, 2, figsize=(13, 6), squeeze=False)
    for j, policy in enumerate(['target_policy', 'target_three']):
        ax = axes[0, j]; values = np.zeros((8, 3))
        for i, (name, dimension) in enumerate(cases):
            for b, budget in enumerate(BUDGETS[:-1]):
                row = next(r for r in transition_rows if r['representation'] == name and int(r['dimension']) == dimension and r['policy'] == policy and int(r['from_budget']) == budget)
                values[i, b] = 100*float(row['query_loss_fraction'])
                ax.text(b, i, f"{values[i, b]:.2f}%\n{float(row['delta_pp']):+.2f} pp", ha='center', va='center', fontsize=8)
        ax.imshow(values, cmap='YlOrRd', vmin=0, vmax=max(5., max(100*float(r['query_loss_fraction']) for r in transition_rows)), aspect='auto')
        ax.set_yticks(range(8), [NAMES[n]+f' {d}D' for n, d in cases] if j == 0 else [], fontsize=8)
        ax.set_xticks(range(3), [f'{x:,} → {y:,}' for x, y in zip(BUDGETS[:-1], BUDGETS[1:])], fontsize=8)
        ax.set_title(LABELS[policy], fontsize=10)
    fig.suptitle('Discrete budget transitions | cell = fraction losing recall, then mean recall change\n'
                 'Query positions and motion remain those of the main depth experiment. This does not establish continuous zoom.', fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, .90]); save(fig, 'depth-context-transitions')
    write(out/'figure-source-rows.json', displayed); write(out/'bindings.json', a.bindings)
    write(out/'summary.json', dict(status='complete', utc=now(), seconds=time.monotonic()-tick, original_contrasts=192,
                                   component_rows=len(components), transition_rows=len(transition_rows), figures=figures,
                                   files={'figure-source-rows.json':sha(out/'figure-source-rows.json')},
                                   bindings_sha256=sha(out/'bindings.json'), verified_bindings=len(a.bindings),
                                   artifact_bytes=bytes_guard(), all_frozen_candidates_displayed=True, new_inference_or_selection=False,
                                   scope='All original exploratory comparisons and descriptive competition/transition cells. Visual review still required.'))


if __name__ == '__main__': run()
