"""Fixed visibility policy: exclusive64 at15, overlap64 at250, parent above.

Only the two newly specified B250 differences receive new intervals. Other
cells retain their original family or are exact construction identities.
"""
import argparse
import copy
import csv
import math
import os
from pathlib import Path
import time
import numpy as np
from common import H, guard, read, write, sha, now
from depth_resolution_math import N, Q, BUDGETS, PANELS, Inputs
from depth_wide_math import allocated
from audit_depth_resolution import complete, stage
from audit_final_fresh_campaign import Audit
from followup_stats import analyze
from report_metric import export

PREFIX = 'depth-context-zoom-'
SEED = 202610197500
CONTROLS = ['policy64', 'flat413']
COLS = [dict(candidate='context_at250', control=c, budget=250) for c in CONTROLS]


def bytes_guard(admission=False):
    guard()
    used = allocated([p for p in H.glob(PREFIX+'*') if p.is_dir()])
    assert used < .015*2**30, 'Context zoom 0.015GiB cap'
    if admission:
        backbone = allocated([p for p in H.glob('depth-backbone-*') if p.is_dir()])
        total = allocated([H])
        reserve = max(0, .015*2**30-used)+max(0, .28*2**30-backbone)+100*2**20
        assert total+reserve < 80*2**30, (total, reserve)
        return dict(campaign_bytes=total, study_bytes=used, reserved_bytes=reserve)
    return used


def compose(exclusive, overlap, parent):
    assert exclusive.shape == overlap.shape == parent.shape
    assert exclusive.ndim == 2 and exclusive.shape[1] == 4
    return np.column_stack([exclusive[:, 0], overlap[:, 1], parent[:, 2:]])


def qualify():
    rng = np.random.default_rng(SEED)
    arrays = [rng.random((17, 4)) for _ in range(3)]
    actual = compose(*arrays)
    expected = np.asarray([[arrays[0][i, 0], arrays[1][i, 1], arrays[2][i, 2], arrays[2][i, 3]] for i in range(17)])
    np.testing.assert_array_equal(actual, expected)
    old = np.column_stack([arrays[0][:, 0], arrays[2][:, 1:]])
    np.testing.assert_array_equal(actual[:, [0, 2, 3]]-old[:, [0, 2, 3]], 0)
    try:
        compose(arrays[0][:, :3], arrays[1], arrays[2])
    except AssertionError:
        rejected = True
    else:
        rejected = False
    assert rejected
    return dict(status='passed', utc=now(), independent_composition_cells=68,
                identity_cells=51, shape_corruption_rejected=True,
                inference_kernel='unchanged followup_stats.analyze/inference',
                new_geometry_or_source_operations=False, quality_read=False)


def inputs(a, name, dimension):
    key = f'{name}-{dimension}d'
    ctx = H/'depth-context-evaluation-v1'/key; cr = complete(a, ctx)
    main = H/'depth-resolution-evaluation-v1'/key; mr = complete(a, main)
    large = H/'large-evaluation-v1'/key; lr = complete(a, large)
    exclusive = a.array(ctx, 'exclusive64-recall.f64.npy', cr)
    overlap = a.array(ctx, 'target-recall.f64.npy', cr)
    parent = a.array(large, 'flat263-long-recall.f64.npy', lr)
    scores = {c: a.array(main, c+'-recall.f64.npy', mr) for c in CONTROLS}
    scores['context_at250'] = compose(exclusive, overlap, parent)
    np.testing.assert_array_equal(scores['context_at250'][:, [0, 2, 3]], scores['policy64'][:, [0, 2, 3]])
    return scores, cr, mr, exclusive, overlap, parent


def run_evaluate(out):
    tick = time.monotonic(); a = Inputs()
    intent = read(H/(PREFIX+'intent-v1.json')); a.bind(H/(PREFIX+'intent-v1.json'))
    assert intent['primary_contrasts'] == COLS and intent['inference']['seed'] == SEED
    amendment = read(H/'campaign-closeout-resource-amendment-v1.json')
    a.bind(H/'campaign-closeout-resource-amendment-v1.json')
    for path, digest in intent['prior_bindings'].items(): a.bind(path, digest)
    for name in intent['admission']['after_reports']:
        stage(a, amendment['dependency_substitution'].get(name, name))
    admission = bytes_guard(admission=True); write(out/'intent.json', intent)
    cases = []
    for name in PANELS:
        for dimension in [2, 3]:
            guard(); key = f'{name}-{dimension}d'; root = out/key; root.mkdir()
            scores, cr, mr, _, _, _ = inputs(a, name, dimension)
            np.save(root/'context_at250-recall.f64.npy', scores['context_at250'])
            delta = np.column_stack([scores['context_at250'][:, 1]-scores[c][:, 1] for c in CONTROLS])
            np.save(root/'query-delta.f64.npy', delta)
            inf = analyze(name, key, delta, COLS, SEED, root)
            for j, c in enumerate(inf['contrasts']):
                c.update(loss_fraction=float(np.mean(delta[:, j] < -1e-13)), gain_fraction=float(np.mean(delta[:, j] > 1e-13)))
            costs = dict(context_at250=copy.deepcopy(cr['full_recipe_costs']['target_policy']),
                         **{c: copy.deepcopy(mr['full_recipe_costs'][c]) for c in CONTROLS})
            transitions = {}
            for label in ['context_at250', 'policy64']:
                diff = np.diff(scores[label], axis=1)
                transitions[label] = [dict(from_budget=x, to_budget=y, mean_delta=float(diff[:, j].mean()),
                    loss_fraction=float(np.mean(diff[:, j] < -1e-13))) for j, (x, y) in enumerate(zip(BUDGETS[:-1], BUDGETS[1:]))]
            record = dict(status='complete', utc=now(), name=name, dimension=dimension, references=N, queries=Q,
                          inference=inf, transitions=transitions, full_recipe_costs=costs,
                          score_means={k: v.mean(0).tolist() for k, v in scores.items()},
                          files={p.name: sha(p) for p in root.glob('*.npy')}, fresh_query_access=False)
            write(root/'complete.json', record); cases.append(dict(name=name, dimension=dimension, receipt_sha256=sha(root/'complete.json')))
            bytes_guard()
    write(out/'bindings.json', a.bindings)
    write(out/'summary.json', dict(status='complete', utc=now(), seconds=time.monotonic()-tick, cases=cases,
          bindings_sha256=sha(out/'bindings.json'), new_contrasts=16, admission=admission, artifact_bytes=bytes_guard()))


def run_audit(out):
    from audit_depth_backbone import verify_statistics
    tick = time.monotonic(); a = Inputs(); upstream = Audit()
    for name in ['depth-context-audit-v1', 'depth-resolution-audit-v1', PREFIX+'evaluation-v1']:
        upstream.stage(name)
    a.bindings.update(upstream.bindings)
    a.bind(H/(PREFIX+'intent-v1.json')); a.bind(H/(PREFIX+'qualification-v2.json'))
    assert read(H/(PREFIX+'qualification-v2.json'))['status'] == 'passed'
    motion_file = H/'depth-resolution-audit-v1/all-query-motion.csv'; a.bind(motion_file)
    motion_rows = list(csv.DictReader(open(motion_file)))
    allrows, groups, transitions, costs = [], [], [], []
    checks = []
    for name in PANELS:
        for dimension in [2, 3]:
            guard(); key = f'{name}-{dimension}d'; root = H/(PREFIX+'evaluation-v1')/key; record = complete(a, root)
            scores, cr, mr, exclusive, overlap, parent = inputs(a, name, dimension)
            actual = a.array(root, 'context_at250-recall.f64.npy', record)
            # Independent column selection, without calling compose().
            for j, array in enumerate([exclusive, overlap, parent, parent]):
                np.testing.assert_array_equal(actual[:, j], array[:, j])
            np.testing.assert_array_equal(actual, scores['context_at250'])
            primary, _, draws = verify_statistics(a, name, key, root, record, scores, COLS, SEED, BUDGETS)
            labels_path = H/'cohorts-v1'/name/'labels.json'; a.bind(labels_path)
            axes = read(labels_path); boundary = a.array(H/'static-evaluation-v2'/key, 'query-boundary.bool.npy')
            axes['boundary'] = np.where(boundary, 'boundary', 'interior')
            for control in CONTROLS:
                for j, budget in enumerate(BUDGETS):
                    delta = actual[:, j]-scores[control][:, j]
                    mean = math.fsum(delta)/Q; lo = hi = None
                    if budget == 250:
                        r = next(x for x in primary if x['control'] == control)
                        lo, hi = r['CI_low_pp'], r['CI_high_pp']; family = 2; provenance = 'new_B250_family2'
                    elif control == 'policy64':
                        np.testing.assert_array_equal(delta, 0); family = 0; provenance = 'exact_construction_identity'
                    else:
                        original = next(c for c in mr['inference']['contrasts'] if c['candidate'] == 'policy64' and c['control'] == 'flat413' and c['budget'] == budget)
                        assert abs(mean-original['delta']) < 2e-13
                        lo, hi = [100*v for v in original['conditional_family_adjusted95_interval']]
                        family = mr['inference']['bootstrap']['family_size']; assert family == 32
                        provenance = 'inherited_main_depth_family32'
                    allrows.append(dict(representation=name, dimension=dimension, candidate='context_at250', control=control,
                        budget=budget, delta_pp=100*mean, CI_low_pp=lo, CI_high_pp=hi, original_family_size=family,
                        interval_provenance=provenance, query_loss_fraction=float(np.mean(delta < -1e-13)),
                        query_gain_fraction=float(np.mean(delta > 1e-13))))
                    for axis, values in axes.items():
                        values = np.asarray(values)
                        for label in sorted(np.unique(values)):
                            mask = values == label; size = int(mask.sum())
                            groups.append(dict(representation=name, dimension=dimension, candidate='context_at250', control=control,
                                budget=budget, axis=axis, group=label, queries=size, eligible=size >= 40,
                                delta_pp=100*math.fsum(delta[mask])/size))
            movement = next(r for r in motion_rows if r['representation'] == name and int(r['dimension']) == dimension and r['transition'] == '64_to_parent')
            for label in ['context_at250', 'policy64']:
                for j, t in enumerate(record['transitions'][label]):
                    diff = scores[label][:, j+1]-scores[label][:, j]
                    assert abs(math.fsum(diff)/Q-t['mean_delta']) < 2e-13
                    assert sum(x < -1e-13 for x in diff)/Q == t['loss_fraction']
                    changes_position = j == (1 if label == 'context_at250' else 0)
                    motion = {k: float(movement[k]) if changes_position else 0. for k in ['median', 'p90', 'p95', 'maximum']}
                    transitions.append(dict(representation=name, dimension=dimension, policy=label,
                        from_budget=BUDGETS[j], to_budget=BUDGETS[j+1], delta_pp=100*t['mean_delta'],
                        query_loss_fraction=t['loss_fraction'], **{'motion_'+k: v for k, v in motion.items()}))
            for label in ['context_at250']+CONTROLS:
                expected = cr['full_recipe_costs']['target_policy'] if label == 'context_at250' else mr['full_recipe_costs'][label]
                assert record['full_recipe_costs'][label] == expected
                costs.append(dict(representation=name, dimension=dimension, policy=label, **expected))
            assert costs[-3]['fit_calls'] == 65 and costs[-3]['fit_row_epochs'] == 413*N
            checks.append(dict(name=name, dimension=dimension, composition_cells=Q*4, bootstrap_draws=draws))
    assert len(allrows) == 64 and len(transitions) == 48 and len(costs) == 24
    for stem, values in [('all-contrasts', allrows), ('all-cohorts', groups), ('all-transitions', transitions)]: export(out/(stem+'.csv'), values)
    write(out/'all-costs.json', costs); write(out/'bindings.json', a.bindings)
    write(out/'summary.json', dict(status='complete', utc=now(), seconds=time.monotonic()-tick,
        cases=checks, new_contrasts=16, inherited_contrasts=24, construction_identities=24,
        display_cells=64, cohort_rows=len(groups), transition_rows=48, cost_rows=24,
        geometry='Reused whole-audited upstream scores; all 65,536 new policy cells independently selected and checked.',
        files={p.name: sha(p) for p in out.iterdir() if p.suffix in ['.csv', '.json'] and p.name != 'bindings.json'},
        bindings_sha256=sha(out/'bindings.json'), verified_bindings=len(a.bindings), artifact_bytes=bytes_guard()))


def run_report(out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from report_depth_resolution import NAMES
    tick = time.monotonic(); a = Audit(); root, summary, _ = a.stage(PREFIX+'audit-v1')
    rows = list(csv.DictReader(open(root/'all-contrasts.csv'))); assert len(rows) == 64
    cases = [(n, d) for n in PANELS for d in [2, 3]]; figures = {}
    def save(fig, stem):
        for suffix in ['png', 'svg']:
            path = out/(stem+'.'+suffix); fig.savefig(path, dpi=150); figures[path.name] = sha(path)
        plt.close(fig)
    fig, axes = plt.subplots(2, 4, figsize=(18, 8))
    for i, control in enumerate(CONTROLS):
        for j, budget in enumerate(BUDGETS):
            ax = axes[i, j]
            for y, (name, d) in enumerate(cases):
                r = next(x for x in rows if x['representation'] == name and int(x['dimension']) == d and x['control'] == control and int(x['budget']) == budget)
                family = int(r['original_family_size']); colour = '#176b61' if family == 2 else '#75689a' if family else '#444444'
                if family: ax.plot([float(r['CI_low_pp']), float(r['CI_high_pp'])], [y, y], c=colour)
                ax.scatter([float(r['delta_pp'])], [y], c=colour, s=18, marker='s' if not family else 'o')
            ax.axvline(0, c='#444', lw=.6); ax.set_ylim(7.5, -.5)
            ax.set_yticks(range(8), [NAMES[n]+f' {d}D' for n, d in cases] if j == 0 else [], fontsize=8)
            ax.set_title(f'Context at250 − {control} | B{budget:,}', fontsize=9); ax.set_xlabel('Recall difference, pp', fontsize=8)
    fig.suptitle('Exclusive64 at15 → secondary-reference context at250 → parent above\n'
        'Green: new 2-contrast family. Purple: inherited original 32-contrast family. Squares: exact construction identity.\n'
        '262,144 references; exposed development queries; no joint-policy coverage or fresh confirmation.', fontsize=10)
    fig.tight_layout(rect=[0, 0, 1, .88]); save(fig, 'context-at250-comparisons')
    ts = list(csv.DictReader(open(root/'all-transitions.csv')))
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    maximum = max(5., max(100*float(r['query_loss_fraction']) for r in ts))
    for j, label in enumerate(['context_at250', 'policy64']):
        ax = axes[j]; values = np.empty((8, 3))
        for i, (name, d) in enumerate(cases):
            for b, budget in enumerate(BUDGETS[:-1]):
                r = next(x for x in ts if x['representation'] == name and int(x['dimension']) == d and x['policy'] == label and int(x['from_budget']) == budget)
                values[i, b] = 100*float(r['query_loss_fraction'])
                ax.text(b, i, f"{values[i,b]:.2f}% loss\n{float(r['delta_pp']):+.2f} pp", ha='center', va='center', fontsize=8)
        ax.imshow(values, cmap='YlOrRd', vmin=0, vmax=maximum, aspect='auto')
        ax.set_yticks(range(8), [NAMES[n]+f' {d}D' for n, d in cases] if j == 0 else [], fontsize=8)
        ax.set_xticks(range(3), ['15 → 250', '250 → 2,000', '2,000 → 16,000']); ax.set_title(label)
    fig.suptitle('Discrete transitions: fraction losing recall and mean change\nContext policy keeps query positions fixed at15→250; switches to parent at250→2,000.', fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, .9]); save(fig, 'context-at250-transitions')
    write(out/'figure-source-rows.json', rows); write(out/'bindings.json', a.bindings)
    write(out/'summary.json', dict(status='complete', utc=now(), seconds=time.monotonic()-tick,
        display_cells=64, transition_rows=48, figures=figures,
        files={'figure-source-rows.json': sha(out/'figure-source-rows.json')},
        bindings_sha256=sha(out/'bindings.json'), verified_bindings=len(a.bindings), artifact_bytes=bytes_guard(),
        scope='All frozen cells; interval families unchanged. Continuous zoom and1M overlap untested. Visual review required.'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('--mode', choices=['qualify', 'evaluate', 'audit', 'report'], required=True)
    mode = parser.parse_args().mode
    if mode == 'qualify':
        result = qualify(); result['implementation_sha256'] = sha(Path(__file__))
        write(H/(PREFIX+'qualification-v2.json'), result)
    else:
        globals()['run_'+mode](Path(os.environ['TRANSFER_OUT']))
