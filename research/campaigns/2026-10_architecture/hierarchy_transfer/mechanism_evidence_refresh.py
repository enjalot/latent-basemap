"""Extend completed evidence and classify observed responses without pooling."""
import argparse
import csv
import os
from pathlib import Path
import time
import numpy as np
from threadpoolctl import threadpool_limits
from common import H, guard, read, write, sha, now
from audit_validation_preparation import Audit, close
from report_metric import export

def csv_rows(path):
    with Path(path).open() as f: return list(csv.DictReader(f))

def exported(path, rows):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    export(path, [{k: row.get(k, '') for k in fields} for row in rows])

def collect(a, intent):
    base, br = a.stage(intent['base_stage'])
    effects = csv_rows(base/'all-completed-original-contrasts.csv')
    for row in effects:
        row.update(space='', truth='', contrast='', old_budget='', population_scope='fixed262K',
            source_report=str(base/'summary.json'), source_report_sha256=sha(base/'summary.json'))
        row['family_size'] = row.pop('original_conditional_family_size')
        for k in ['dimension', 'budget', 'references', 'queries', 'family_size']: row[k] = int(row[k])
        for k in ['delta_pp', 'CI_low_pp', 'CI_high_pp']: row[k] = float(row[k])
    assert len(effects) == 1920
    provenance = []
    for entry in intent['reports']:
        root, summary = a.stage(entry['report'])
        assert sha(root/'summary.json') == entry['summary_sha256']
        stage, stage_summary = a.stage(entry['evaluation'])
        values = csv_rows(root/'all-fixed-contrasts.csv')
        assert len(values) == entry['rows']
        cases = {f"{c['name']}-{c['dimension']}d": c for c in stage_summary['cases']}
        cache = {}
        for case, binding in cases.items():
            a.bind(stage/case/'complete.json', binding['receipt_sha256'])
            cache[case] = a.receipt(stage/case)
        for row in values:
            guard(); case = f"{row['representation']}-{row['dimension']}d"; r = cache[case]
            inf = r['inference']; family = inf['bootstrap']['family_size']
            assert family == int(row['family_size']) == entry['family_size']
            c = next(c for c in inf['contrasts'] if all(str(c.get(k, '')) == row[k]
                for k in ['candidate', 'control', 'space', 'truth', 'contrast', 'budget', 'old_budget']))
            lo, hi = c['conditional_family_adjusted95_interval']
            close(float(row['delta_pp']), 100*c['delta'])
            close([float(row['CI_low_pp']), float(row['CI_high_pp'])], [100*lo, 100*hi])
            for k in ['dimension', 'budget', 'family_size']: row[k] = int(row[k])
            for k in ['delta_pp', 'CI_low_pp', 'CI_high_pp']: row[k] = float(row[k])
            population = entry['population_scope']
            references = r.get('references', entry['references'])
            if row['truth'] == 'population_specific_source15':
                population, references = 'interaction_1M_minus_262K_with_population_specific_source_truth', None
            if entry['evaluation'] == 'million-support-evaluation-v2':
                assert row['truth'] in ['current1M', 'prefix262K']
                references = 1048576 if row['truth'] == 'current1M' else 262144
                population = 'fixed1M' if references == 1048576 else 'fixed262K'
            row.update(study=entry['evaluation'], references=references, queries=2048,
                population_scope=population, map_scope=entry['map_scope'],
                source_case_and_cohort_receipt=str(stage/case/'complete.json'), source_receipt_sha256=sha(stage/case/'complete.json'),
                source_report=str(root/'summary.json'), source_report_sha256=sha(root/'summary.json'))
            effects.append(row)
        provenance.append({'report': entry['report'], 'evaluation': entry['evaluation'],
            'cases': len(cases), 'rows': len(values), 'family_size': entry['family_size'],
            'cohort_export': str(root/'all-cohort-results.csv'), 'cohort_export_sha256': sha(root/'all-cohort-results.csv')})
    assert len(effects) == intent['expected_rows']
    return effects, provenance, base

def select(rows, name, d, stage, candidate='', control='', budget=15, space='', contrast='', truth=None):
    result = [r for r in rows if r['representation'] == name and r['dimension'] == d and r['study'] == stage
        and r['candidate'] == candidate and r['control'] == control and r['budget'] == budget
        and r.get('space', '') == space and r.get('contrast', '') == contrast
        and (truth is None or r.get('truth', '') == truth)]
    assert len(result) <= 1
    return result[0] if result else None

def response_columns(name):
    core = name in ['monet-clip512', 'monet-dino1536', 'openalex', 'jina-fineweb']
    original = [
        ('raw_frame_fine_B15', dict(stage='placement-mechanism-v1', candidate='D_raw_sorted_then_align', control='C_local_aligned', space='exclusive_fine')),
        ('restricted_negative_pool_global_B15', dict(stage='placement-mechanism-v1', candidate='B_local_stitched', control='A_restricted_neighbors', space='global')),
        ('mature_policy_B15', dict(stage='scaled-evaluation-v1' if core else 'mature-transfer-evaluation-v1',
            candidate='parent200_local33' if core else 'mature_fine15', control='flat263_long')),
        ('mature_policy_B2000', dict(stage='scaled-evaluation-v1' if core else 'mature-transfer-evaluation-v1',
            candidate='parent200_local33' if core else 'mature_fine15', control='flat263_long', budget=2000)),
        ('local100_minus33_parent200_B15', dict(stage='hierarchy-duration-evaluation-v1', contrast='local_effect_parent200', space='exclusive_fine') if core else
            dict(stage='long-local-transfer-evaluation-v1', candidate='local100', control='local33', space='exclusive_fine')),
        ('local100_minus33_parent200_B250', dict(stage='hierarchy-duration-evaluation-v1', contrast='local_effect_parent200', space='exclusive_fine', budget=250) if core else
            dict(stage='long-local-transfer-evaluation-v1', candidate='local100', control='local33', space='exclusive_fine', budget=250)),
        ('wide_target_minus_exclusive_B15', dict(stage='wide-context-evaluation-v1', candidate='target', control='exclusive')),
        ('wide_target_minus_exclusive_B1000', dict(stage='wide-context-evaluation-v1', candidate='target', control='exclusive', budget=1000)),
        ('wide_mature_policy_B15', dict(stage='scaled-wide-evaluation-v2', candidate='parent200_local33', control='flat263_long')),
        ('wide_mature_policy_B2000', dict(stage='scaled-wide-evaluation-v2', candidate='parent200_local33', control='flat263_long', budget=2000)),
        ('support262K_minus65K_epoch200_B15', dict(stage='support-dose-factorial-evaluation-v1', contrast='support_effect_200')),
        ('support262K_minus65K_epoch200_B2000', dict(stage='support-dose-factorial-evaluation-v1', contrast='support_effect_200', budget=2000)),
        ('epochs800_minus200_support262K_B15', dict(stage='support-dose-factorial-evaluation-v1', contrast='dose_effect_large')),
        ('epochs800_minus200_support262K_B2000', dict(stage='support-dose-factorial-evaluation-v1', contrast='dose_effect_large', budget=2000)),
        ('prescale_without_rigid_global_B15', dict(stage='placement-frame-evaluation-v1', contrast='scale_without_rigid', space='global')),
        ('rigid_without_scale_global_B15', dict(stage='placement-frame-evaluation-v1', contrast='rigid_without_scale', space='global')),
        ('scale_by_rigid_interaction_global_B15', dict(stage='placement-frame-evaluation-v1', contrast='scale_by_rigid_interaction', space='global')),
    ]
    backbone = [
        ('parent263_minus200_local100_B15', dict(stage='backbone-hierarchy-evaluation-v1',
            candidate='fine263', control='fine200', space='exclusive_fine')),
        ('backbone_policy_minus_flat413_B15', dict(stage='backbone-hierarchy-evaluation-v1',
            candidate='backbone_fine15', control='flat413_long', space='multilevel_policy')),
        ('backbone_policy_minus_flat413_B2000', dict(stage='backbone-hierarchy-evaluation-v1',
            candidate='backbone_fine15', control='flat413_long', space='multilevel_policy', budget=2000)),
    ]
    blends = [(f'backbone_blend{fraction}_minus_flat413_B{budget}',
        dict(stage='backbone-static-blend-evaluation-v1', candidate=f'local_fraction{fraction}',
            control='flat413_long', space='static_global', budget=budget))
        for fraction in ['0.25', '0.5', '0.75', '1'] for budget in [15, 250, 2000, 16000]]
    million = [(f'million200_minus_large800_{truth}_B{budget}',
        dict(stage='million-support-evaluation-v2', candidate='million200',
             control='large800', truth=truth, budget=budget))
        for truth, budgets in [('current1M', [15, 250, 2000, 16000, 64000]),
                                ('prefix262K', [15, 250, 2000, 16000])]
        for budget in budgets]
    wide_hierarchy = [
        (f'wide_local100_minus33_B{budget}', dict(stage='hierarchy-wide-extension-evaluation-v2',
            candidate='fine200long', control='fine200short', space='exclusive_fine', budget=budget))
        for budget in [15, 250]] + [
        (f'wide_parent263_minus200_local100_B{budget}', dict(stage='hierarchy-wide-extension-evaluation-v2',
            candidate='fine263long', control='fine200long', space='exclusive_fine', budget=budget))
        for budget in [15, 250]] + [
        (f'wide_backbone_policy_minus_flat413_B{budget}', dict(stage='hierarchy-wide-extension-evaluation-v2',
            candidate='backbone_fine15', control='flat413_long', space='multilevel_policy', budget=budget))
        for budget in [15, 250, 2000, 16000, 64000]]
    wide_blends = [(f'wide_blend{fraction}_minus_flat413_B{budget}',
        dict(stage='backbone-wide-blend-evaluation-v1', candidate=f'local_fraction{fraction}',
            control='flat413_long', space='static_global', truth='current1M', budget=budget))
        for fraction in ['0.25', '0.5', '0.75', '1'] for budget in [15, 250, 2000, 16000, 64000]]
    interactions = [(f'wide_blend{fraction}_reference_interaction_B{budget}',
        dict(stage='backbone-wide-blend-evaluation-v1', candidate=f'local_fraction{fraction}',
            control='flat413_long', space='static_global', truth='population_specific_source15',
            contrast='reference_expansion_interaction', budget=budget))
        for fraction in ['0.25', '0.5', '0.75', '1'] for budget in [15, 250, 2000, 16000]]
    return original + backbone + blends + million + wide_hierarchy + wide_blends + interactions

def classifications(intent, rows, geometry):
    classes, display = [], []
    for name in intent['panels']:
        g = next(r for r in geometry if r['representation'] == name and r['support_rows'] == '262144')
        result = {'representation': name, 'same_family_NN1_percent_262K': 100*float(g['same_family_nearest_neighbor_fraction']),
            'outside_family_TWONN_ratio_262K': float(g['TWONN_outside_over_raw_ratio']),
            'mean_direction_norm_262K': float(g['mean_direction_norm']),
            'participation_rank_over_width_262K': float(g['participation_rank_over_embedding_width'])}
        for label, spec in response_columns(name):
            signs = []
            for d in [2, 3]:
                match = select(rows, name, d, **spec)
                signs.append(match['interval_sign'] if match else 'not_in_completed_evidence')
                display.append({'representation': name, 'dimension': d, 'mechanism': label,
                    'delta_pp': match['delta_pp'] if match else None,
                    'CI_low_pp': match['CI_low_pp'] if match else None,
                    'CI_high_pp': match['CI_high_pp'] if match else None,
                    'family_size': match['family_size'] if match else None,
                    'interval_sign': signs[-1], 'source_case_receipt': match['source_case_and_cohort_receipt'] if match else None})
            result[label+'_2D_then3D'] = '/'.join(signs)
        result['scope'] = 'Retrospective intervention-response description, not a predictive or causal classifier. Missing effects remain unassessed; paired representations are not independent corpora.'
        classes.append(result)
    return classes, display

def plot(out, intent, display):
    columns = [x[0] for x in response_columns(intent['panels'][0])]
    original_labels = ['Raw insertion frame\nfine B15','Restrict negative pool\nstatic B15','Mature fine/parent\npolicy B15','Mature fine/parent\npolicy B2000',
        'Local100−33\nparent200 fine B15','Local100−33\nparent200 fine B250','1M context union\nminus exclusive B15','1M context union\nminus exclusive B1000',
        '1M mature fine/parent\npolicy B15','1M mature fine/parent\npolicy B2000',
        'Support262K−65K\n200epochs B15','Support262K−65K\n200epochs B2000',
        '800−200epochs\n262Ksupport B15','800−200epochs\n262Ksupport B2000',
        'Pre-scale, no rigid\nstatic B15','Rigid, no pre-scale\nstatic B15','Scale × rigid\nstatic B15']
    followup_labels = ['Parent263−200\nlocal100 fine B15', 'Parent263/local100\npolicy−flat413 B15',
        'Parent263/local100\npolicy−flat413 B2000'] + [
        f'Local fraction {fraction}\nstatic−flat413 B{budget}'
        for fraction in ['0.25', '0.5', '0.75', '1'] for budget in [15, 250, 2000, 16000]]
    plot_panel(out, intent, display, columns[:17], original_labels, 'mechanism-response-matrix',
        'Observed mechanism responses across embedding spaces',
        '* Original conditional interval excludes zero; families differ: placement46, core mature20, extra mature12, core duration18, extra duration6, wide context80, wide mature25, support/dose20, frame30.\n'
        '2,048 exposed development query families; fixed262K references except four columns labeled1M. Different controls/work/view semantics; no pooled inference.')
    plot_panel(out, intent, display, columns[17:36], followup_labels, 'backbone-blend-response-matrix',
        'Stronger parent and fixed static blends across embedding spaces',
        '* Original conditional interval excludes zero; stronger-parent families11 and static-blend families32. All four fixed blend fractions and all four budgets are shown against flat413.\n'
        '2,048 exposed development query families; fixed262K references. Hierarchy/blends and flat413 match training rows × epochs, not total compute: 17 versus1 fit nodes, two versus1 placement passes.\n'
        'Fine263−fine200 also changes the parent, partition, route and initialization. Policies switch views; static blends retain one coordinate map. No pooled inference or selected blend winner.')
    million_labels = [f'{population} references\n1M/200−262K/800\nB{budget:,}'
        for population, budgets in [('1M', [15, 250, 2000, 16000, 64000]),
                                   ('262K', [15, 250, 2000, 16000])]
        for budget in budgets]
    plot_panel(out, intent, display, columns[36:45], million_labels, 'support-scale-response-matrix',
        'Support scale at matching training row-epochs, across two reference populations',
        '* Original conditional interval excludes zero; original18-contrast families. Both fits use209,715,200 training row-epochs; observed1M fits take1.68–2.28 times as long.\n'
        '2,048 exposed development query families. Source15 truth is recomputed for each reference population; this does not isolate density from truth changes.\n'
        'Four representations of three corpus families were tested at1M support. The remaining spaces are unassessed at this scale; no pooled inference or universal support recommendation.')
    wide_hierarchy_labels = [f'1M references\nLocal100−33\nfine B{b:,}' for b in [15, 250]] + [
        f'1M references\nParent263−200\nlocal100 fine B{b:,}' for b in [15, 250]] + [
        f'1M references\nBackbone−flat413\npolicy B{b:,}' for b in [15, 250, 2000, 16000, 64000]]
    plot_panel(out, intent, display, columns[45:54], wide_hierarchy_labels, 'wide-hierarchy-response-matrix',
        'Hierarchy duration and stronger parent at one million references',
        '* Original20-contrast conditional families; 2,048 exposed development queries. Four core representations of three corpus families.\n'
        'Local duration changes preserve the parent; parent changes also change partitions, routes and initialization. Broad policy scores equal parent263 by construction.\n'
        'Backbone and flat413 match training row-epochs, not full work; unresolved intervals do not establish noninferiority.')
    wide_blend_labels = [f'1M references\nLocal fraction {fraction}\nstatic−flat413 B{b:,}'
        for fraction in ['0.25', '0.5', '0.75', '1'] for b in [15, 250, 2000, 16000, 64000]]
    plot_panel(out, intent, display, columns[54:74], wide_blend_labels, 'wide-blend-response-matrix',
        'All fixed static blends at one million references',
        '* Original56-contrast conditional families; all fractions and budgets against flat413. Four core representations of three corpus families.\n'
        'Same fits and query coordinates as the262K panel, but population-specific source15 truth. One final coordinate map still requires both placements.\n'
        'Local gains and intermediate losses are both preserved; this panel does not select a blend or establish a corpus-level recipe.')
    interaction_labels = [f'1M−262K effect change\nLocal fraction {fraction}\nB{b:,}'
        for fraction in ['0.25', '0.5', '0.75', '1'] for b in [15, 250, 2000, 16000]]
    plot_panel(out, intent, display, columns[74:90], interaction_labels, 'blend-population-interaction-matrix',
        'How reference expansion changes each blend versus flat413',
        '* Original56-contrast conditional families. Interaction = (blend−flat413 at1M) − (blend−flat413 at262K), on the same2,048 query identities.\n'
        'Reference expansion changes source15 truth as well as candidate competition. This is not an isolated density intervention.\n'
        'Every fixed fraction and common budget is retained; no pooled inference, selected fraction or independent-corpus claim for matched models.')

def plot_panel(out, intent, display, columns, labels, filename, title, panel_note):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    cases = [(n, d) for n in intent['panels'] for d in [2, 3]]
    lookup = {(r['representation'], r['dimension'], r['mechanism']): r for r in display}
    data = np.full((len(cases), len(columns)), np.nan)
    for i, (name, d) in enumerate(cases):
        for j, c in enumerate(columns):
            r = lookup[(name, d, c)]
            if r['delta_pp'] is not None: data[i, j] = r['delta_pp']
    assert len(columns) == len(labels)
    fig, ax = plt.subplots(figsize=(2.15*len(columns), 10))
    cmap = plt.get_cmap('RdBu').copy(); cmap.set_bad('#e8e8e8')
    heat = ax.imshow(data, cmap=cmap, vmin=-10, vmax=10, aspect='auto')
    for i, (name, d) in enumerate(cases):
        for j, c in enumerate(columns):
            r = lookup[(name, d, c)]
            text = 'unassessed' if r['delta_pp'] is None else f"{r['delta_pp']:+.2f}"+('*' if r['interval_sign'] != 'crosses_zero' else '')
            ax.text(j, i, text, ha='center', va='center', fontsize=8,
                color='white' if np.isfinite(data[i, j]) and abs(data[i, j]) > 6 else '#111')
    ax.set_yticks(range(16), [f'{n} / {d}D' for n, d in cases], fontsize=9)
    ax.set_xticks(range(len(columns)), labels, fontsize=9); ax.xaxis.tick_top(); ax.tick_params(length=0, pad=8)
    for y in np.arange(1.5, 16, 2): ax.axhline(y, color='white', lw=1.5)
    fig.colorbar(heat, ax=ax, label='Recall difference (percentage points)', shrink=.8, extend='both')
    ax.set_title(title, pad=45, fontsize=16)
    note = (panel_note+'\n'
        f'Five corpus families/eight representations. Missing cells are unassessed, not zeros. The full{intent["expected_rows"]:,}-contrast export retains comparisons omitted here.\n'
        'Geometry profiles describe these exact samples. They do not establish model-only causes or predict behavior on a new corpus.')
    footer = fig.text(.015, .012, note, fontsize=8, va='bottom')
    fig.tight_layout(rect=(0, .14, 1, .98)); fig.canvas.draw()
    box = footer.get_window_extent(fig.canvas.get_renderer())
    assert box.x1 < fig.bbox.width and box.y1 < ax.get_tightbbox(fig.canvas.get_renderer()).y0
    boxes = [t.get_window_extent(fig.canvas.get_renderer()) for t in ax.get_xticklabels()]
    assert all(a.x1+3 < b.x0 for a, b in zip(boxes[:-1], boxes[1:]))
    for ext in ['png', 'svg']: fig.savefig(out/f'{filename}.{ext}', dpi=150)
    plt.close(fig)

def run(intent_name):
    tick = time.monotonic(); out = Path(os.environ['TRANSFER_OUT']); a = Audit()
    p = H/intent_name; a.bind(p); intent = read(p); write(out/'intent.json', intent)
    for descriptor in intent.get('audits', []):
        folder, summary = a.stage(descriptor['stage']); a.bind(folder/'summary.json', descriptor['summary_sha256'])
    descriptive = []
    for descriptor in intent.get('descriptive_diagnostics', []):
        folder, summary = a.stage(descriptor['stage']); a.bind(folder/'summary.json', descriptor['summary_sha256'])
        for name, digest in summary.get('files', {}).items(): a.bind(folder/name, digest)
        descriptive.append({**descriptor, 'case_rows': summary['case_rows'], 'cohort_rows': summary['cohort_rows'],
            'scope': summary['scope'], 'included_in_inferential_contrast_count': False})
    write(out/'descriptive-diagnostic-provenance.json', descriptive)
    effects, provenance, base = collect(a, intent)
    geometry = csv_rows(base/'training-space-descriptors.csv'); pairs = csv_rows(base/'matched-model-neighbor-agreement.csv')
    classes, display = classifications(intent, effects, geometry)
    for filename, values in [('all-completed-original-contrasts.csv', effects), ('training-space-descriptors.csv', geometry),
        ('matched-model-neighbor-agreement.csv', pairs), ('intervention-response-descriptions.csv', classes),
        ('displayed-responses-and-original-intervals.csv', display), ('source-provenance.csv', provenance)]: exported(out/filename, values)
    plot(out, intent, display)
    write(out/'bindings.json', a.bindings)
    write(out/'summary.json', {'status': 'complete', 'utc': now(), 'seconds': time.monotonic()-tick,
        'contrasts': len(effects), 'geometry_rows': len(geometry), 'matched_pairs': len(pairs), 'representations': len(classes),
        'provenance': provenance, 'verified_bindings': len(a.bindings), 'bindings_sha256': sha(out/'bindings.json'),
        'files': {p.name: sha(p) for p in out.iterdir() if p.suffix in ['.csv', '.png', '.svg']},
        'descriptive_diagnostic_provenance_sha256': sha(out/'descriptive-diagnostic-provenance.json'),
        'no_new_inference_or_map_quality': True, 'fresh_queries_opened': False,
        'scope': intent['scope']})

if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--intent-name', default='mechanism-evidence-refresh-intent-v1.json')
    with threadpool_limits(limits=2): run(p.parse_args().intent_name)
