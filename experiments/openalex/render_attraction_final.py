"""Plot the complete, independently audited attraction family without rescoring."""
from datetime import datetime, timezone
import csv
import hashlib
import json
import os
from pathlib import Path
import resource
import shutil
import time

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

C = Path('/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017')
STUDY = C / 'affinity-training-v1'
OUT = STUDY / 'figures-v1'
EXECUTION = STUDY / 'final-figure-execution.json'
PANELS = {'original250k': [15, 30, 50, 100, 250, 500, 1000, 2000],
          'density2m': [15, 250, 2000, 16000]}
METRICS = ['original_B15', 'original_B250', 'original_B2000', 'original_continuity',
           'dense_B15', 'dense_B250', 'dense_B2000', 'dense_B16000', 'dense_continuity']
ARMS = [('original', 'Historical 15-neighbor recipe', '#444444', '--'),
        ('k15-uniform', '15 neighbors, uniform control', '#3377aa', '-'),
        ('k15-weighted', '15 neighbors, weighted', '#159b8b', '-'),
        ('k300-uniform', '300 neighbors, uniform', '#d58132', '-'),
        ('k300-weighted', '300 neighbors, weighted', '#9161ac', '-')]


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def checked(path, expected, bindings):
    digest = sha(path)
    if digest != expected:
        raise ValueError('Changed figure input: ' + str(path))
    bindings[str(path)] = digest


def active(identity):
    path = Path('/proc') / str(identity['pid']) / 'stat'
    try:
        fields = path.read_text().rsplit(')', 1)[1].split()
    except FileNotFoundError:
        return False
    return fields[0] != 'Z' and int(fields[19]) == identity['start_ticks']


def qualify():
    execution = read(EXECUTION)
    bindings = {str(EXECUTION): sha(EXECUTION)}
    manifest = Path(__file__).with_name('manifest.json')
    checked(manifest, execution['manifest_sha256'], bindings)
    for name, digest in read(manifest).items():
        checked(manifest.parent / name, digest, bindings)
    checked(STUDY / 'contract.json', execution['study_contract_sha256'], bindings)
    checked(STUDY / 'audit-execution.json', execution['audit_execution_sha256'], bindings)
    checked(STUDY / 'window.json', execution['window_sha256'], bindings)
    # Refuse before creating a figure directory if the complete family is absent.
    required = ['terminal.json', 'comparison.json', 'result-audit.json', 'audit-terminal.json']
    missing = [name for name in required if not (STUDY / name).exists()]
    if missing:
        raise RuntimeError('Audited final family is not ready: ' + ', '.join(missing))
    terminal, result, audit, audit_terminal = [read(STUDY / name) for name in required]
    if (terminal['status'] != 'complete' or not terminal['all_children_exited']
            or audit['status'] != 'passed' or audit_terminal['status'] != 'passed'
            or not audit_terminal['all_audit_children_exited'] or audit['final_test_queries_used']
            or not audit['all16_checkpoints_and_model_exports_match'] or not audit['all_decisions_replayed']
            or result['status'] != 'complete' or result['final_test_queries_used']
            or result['selection_updates'] != 300000 or result['family_size'] != 126
            or result['bootstrap_resamples'] != 100000 or result['recipe'] != 'native'):
        raise ValueError('Incomplete or unqualified attraction family')
    for record in [terminal, audit]:
        checked(STUDY / 'comparison.json', record['comparison_sha256'], bindings)
    checked(STUDY / 'contract.json', result['contract_sha256'], bindings)
    checked(STUDY / 'result-audit.json', audit_terminal['result_audit_sha256'], bindings)
    checked(STUDY / 'audit-execution.json', audit['audit_execution_sha256'], bindings)
    checked(C / 'affinity-result-audit-code-v1/audit_affinity_result.py', audit['worker_sha256'], bindings)
    checked(C / 'affinity-training-code-v1/affinity_study_scoring.py',
            result['worker_sha256'], bindings)
    for name in required:
        bindings[str(STUDY / name)] = sha(STUDY / name)
    for identity in execution['prerequisites']:
        if active(identity):
            raise RuntimeError('A prerequisite process has not exited')
    for name, digest in result['input_receipts_sha256'].items():
        checked(Path(name), digest, bindings)
    return execution, result, bindings


def load_panel(folder, panel, bindings):
    path = folder / panel / 'score.json'
    record = read(path)
    if (record['status'] != 'complete' or record['final_test_queries_used']
            or record['budgets'] != PANELS[panel]):
        raise ValueError('Changed evaluation panel')
    bindings[str(path)] = sha(path)
    checked(path.parent / 'recall.f64.npy', record['recall_sha256'], bindings)
    checked(path.parent / 'continuity.f64.npy', record['continuity_sha256'], bindings)
    values = np.load(path.parent / 'recall.f64.npy')
    continuity = np.load(path.parent / 'continuity.f64.npy')
    if values.shape != (5000, len(PANELS[panel])) or continuity.shape != (5000,):
        raise ValueError('Changed query count or metric shape')
    if (not np.isfinite(values).all() or not np.isfinite(continuity).all()
            or np.any(values < 0) or np.any(values > 1)
            or np.any(np.diff(values, axis=1) < -1e-14)):
        raise ValueError('Invalid recall values')
    mean = values.mean(axis=0)
    np.testing.assert_allclose(mean, record['recall'], atol=1e-14, rtol=0)
    np.testing.assert_allclose(continuity.mean(), record['continuity'], atol=1e-14, rtol=0)
    return {'budgets': PANELS[panel], 'recall': mean.tolist(),
            'continuity': float(continuity.mean())}


def load_plot_data(result, bindings, check):
    cells, metric_means = {}, {}
    for dimension in [2, 3]:
        for arm, _, _, _ in ARMS:
            check()
            name = f'original-{dimension}d' if arm == 'original' else f'{dimension}d-{arm}'
            folder = (C / f'native-local-cap-v1/control-{dimension}d' if arm == 'original'
                      else STUDY / 'scores' / f'{name}-u0300000')
            if arm != 'original':
                complete = read(folder / 'complete.json')
                checked(folder / 'complete.json', result['input_receipts_sha256'][str(folder / 'complete.json')], bindings)
                for panel, digest in complete['score_sha256'].items():
                    checked(folder / panel / 'score.json', digest, bindings)
            else:
                for panel in PANELS:
                    path = folder / panel / 'score.json'
                    checked(path, result['input_receipts_sha256'][str(path)], bindings)
            cells[name] = {panel: load_panel(folder, panel, bindings) for panel in PANELS}
            original, dense = cells[name]['original250k'], cells[name]['density2m']
            metric_means[name] = np.array([original['recall'][PANELS['original250k'].index(k)]
                                           for k in [15, 250, 2000]] + [original['continuity']]
                                          + dense['recall'] + [dense['continuity']])
    rows = []
    for name, candidate in result['candidate_results'].items():
        for control, contrast in candidate['controls'].items():
            if contrast['metrics'] != METRICS or contrast['candidate'] != name or contrast['control'] != control:
                raise ValueError('Changed contrast order')
            np.testing.assert_allclose(metric_means[name] - metric_means[control],
                                       contrast['difference'], atol=1e-13, rtol=0)
            rows.append(contrast)
        assert candidate['passes_development_screen'] == all(
            c['passes_against_control'] for c in candidate['controls'].values())
    for contrast in result['interactions']:
        dimension = contrast['dimension']
        expected = (metric_means[f'{dimension}d-k300-weighted'] - metric_means[f'{dimension}d-k300-uniform']
                    - metric_means[f'{dimension}d-k15-weighted'] + metric_means[f'{dimension}d-k15-uniform'])
        np.testing.assert_allclose(expected, contrast['difference'], atol=1e-13, rtol=0)
        rows.append(contrast)
    if len(cells) != 10 or len(rows) != 14:
        raise ValueError('Incomplete plotted family')
    for row in rows:
        ci = np.asarray(row['family95_intervals'])
        if row['metrics'] != METRICS or ci.shape != (9, 2) or not np.isfinite(ci).all() or np.any(ci[:, 0] > ci[:, 1]):
            raise ValueError('Invalid audited intervals')
    return cells, rows


def save_figure(fig, stem):
    for extension in ['png', 'svg']:
        fig.savefig(OUT / f'{stem}.{extension}', dpi=160, facecolor='white')
    plt.close(fig)


def plot_recall(cells):
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    fig.subplots_adjust(left=.08, right=.97, top=.84, bottom=.20, wspace=.22, hspace=.36)
    fig.suptitle('Attraction support and weighting at matched training dose', x=.08, y=.97,
                 ha='left', fontsize=17)
    fig.text(.08, .925, '2M training rows · 300K total updates · 100K added from the same 200K parents', fontsize=11)
    fig.text(.08, .888, 'Same 5K development queries; all eight fits and the final comparison independently audited.', fontsize=10)
    maximum = max(max(panel['recall']) for cell in cells.values() for panel in cell.values())*100
    upper = min(100., max(85., np.ceil((maximum+3)/5)*5))
    for row, dimension in enumerate([2, 3]):
        for col, panel in enumerate(PANELS):
            ax = axes[row, col]
            for arm, label, color, style in ARMS:
                name = f'original-{dimension}d' if arm == 'original' else f'{dimension}d-{arm}'
                data = cells[name][panel]
                ax.plot(data['budgets'], np.asarray(data['recall'])*100, style,
                        marker='o', markersize=3, linewidth=1.6, color=color, label=label)
            ax.set_title(f'{dimension}D · ' + ('250K references' if col == 0 else '2M references'), loc='left')
            ax.set_xscale('log')
            ticks = [15, 250, 2000] if col == 0 else [15, 250, 2000, 16000]
            ax.set_xticks(ticks, [f'{v:,}' for v in ticks])
            ax.set_ylim(0, upper)
            ax.set_xlabel('Map candidates inspected')
            if col == 0:
                ax.set_ylabel('Source-neighbor recall (%)')
            ax.grid(axis='y', alpha=.2)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, bbox_to_anchor=(.075, .12), loc='center left',
               ncols=2, frameon=False, fontsize=10)
    fig.text(.08, .052, 'Uniform15 controls the new graph and draw cadence. The historical recipe remains a second control.', fontsize=9)
    fig.text(.08, .027, 'Adaptive development evidence; reference density changes neighbor truth. Final test queries remain sealed.', fontsize=9)
    save_figure(fig, 'attraction-recall')


def plot_tight(result):
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5))
    fig.subplots_adjust(left=.16, right=.97, top=.83, bottom=.18, wspace=.42, hspace=.42)
    fig.suptitle('Tight-neighbor changes against both controls', x=.08, y=.97, ha='left', fontsize=17)
    fig.text(.08, .92, 'B15 source-neighbor recall · changes in percentage points · 300K total updates', fontsize=11)
    fig.text(.08, .88, 'Intervals reuse the registered 100K paired-query draws and Bonferroni family of 126.', fontsize=10)
    extent = [0., 1.]
    for candidate in result['candidate_results'].values():
        for contrast in candidate['controls'].values():
            extent.extend((np.asarray(contrast['family95_intervals'])[[0, 4]]*100).ravel().tolist())
            extent.extend((np.asarray(contrast['difference'])[[0, 4]]*100).tolist())
    margin = max(.15, (max(extent)-min(extent))*.08)
    for row, dimension in enumerate([2, 3]):
        for col, metric in enumerate([0, 4]):
            ax = axes[row, col]
            ax.axvline(0, color='#777', linewidth=.8)
            ax.axvline(1, color='#999', linestyle='--', linewidth=1)
            for y, (arm, _, color, _) in enumerate(ARMS[2:]):
                name = f'{dimension}d-{arm}'
                for control, marker, offset in [(f'{dimension}d-k15-uniform', 'o', -.12),
                                                 (f'original-{dimension}d', 'D', .12)]:
                    contrast = result['candidate_results'][name]['controls'][control]
                    mean = contrast['difference'][metric]*100
                    lower, upper = np.asarray(contrast['family95_intervals'][metric])*100
                    # Draw interval endpoints directly; bootstrap intervals need not enclose their point estimate.
                    ax.hlines(y+offset, lower, upper, color=color, linewidth=1.8)
                    ax.scatter([mean], [y+offset], marker=marker, s=34, edgecolor=color,
                               facecolor=color if marker == 'o' else 'white', zorder=3)
            ax.set_yticks(range(3), ['15 · weighted', '300 · uniform', '300 · weighted'])
            ax.set_ylim(2.55, -.55)
            ax.set_xlim(min(extent)-margin, max(extent)+margin)
            ax.set_title(f'{dimension}D · ' + ('250K references' if col == 0 else '2M references'), loc='left')
            ax.set_xlabel('Tight-recall change (percentage points)')
            ax.grid(axis='x', alpha=.15)
    legend = [Line2D([], [], marker='o', color='#555', linestyle='none', label='Versus common uniform15'),
              Line2D([], [], marker='D', markerfacecolor='white', color='#555', linestyle='none', label='Versus historical recipe'),
              Line2D([], [], color='#999', linestyle='--', label='Required +1 pp point gain')]
    fig.legend(handles=legend, loc='lower left', bbox_to_anchor=(.075, .075), ncols=3, frameon=False)
    fig.text(.08, .045, 'A development pass also requires positive tight lower bounds and broader-recall, continuity and cohort retention.', fontsize=9)
    fig.text(.08, .02, 'Both controls must pass. Query-bootstrap intervals do not measure training-seed variation; no automatic promotion.', fontsize=9)
    save_figure(fig, 'attraction-tight-changes')


def run():
    started = time.monotonic()
    execution, result, bindings = qualify()
    deadline = min(time.time()+execution['maximum_seconds'], read(STUDY/'window.json')['deadline_timestamp'])
    def check():
        available = int(next(line.split()[1] for line in Path('/proc/meminfo').read_text().splitlines()
                             if line.startswith('MemAvailable:')))*1024
        if time.time() >= deadline:
            raise TimeoutError('Figure window expired')
        if shutil.disk_usage(C).free < 150*2**30 or available < 16*2**30:
            raise MemoryError('Figure disk or host-memory floor')
        if resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024 > 2*2**30:
            raise MemoryError('Figure process exceeds2GiB RSS')
    check()
    if OUT.exists():
        raise FileExistsError('Preserve previous figures')
    cells, rows = load_plot_data(result, bindings, check)
    OUT.mkdir()
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10,
                         'axes.spines.top': False, 'axes.spines.right': False})
    plot_recall(cells)
    check()
    plot_tight(result)
    check()
    data = {'cells': cells, 'contrasts': rows, 'candidate_results': result['candidate_results'],
            'input_sha256': bindings, 'metrics': METRICS, 'units': 'fractions; figures convert to percent or percentage points'}
    (OUT/'plot-data.json').write_text(json.dumps(data, indent=2)+'\n')
    with (OUT/'contrasts.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['kind', 'dimension', 'candidate_or_expression', 'control', 'metric',
                         'difference', 'family95_lower', 'family95_upper', 'passes_against_control'])
        for row in rows:
            for index, metric in enumerate(METRICS):
                writer.writerow([row['kind'], row['dimension'], row.get('candidate', row.get('expression')),
                                 row.get('control', ''), metric, row['difference'][index],
                                 *row['family95_intervals'][index], row.get('passes_against_control', '')])
    check()
    complete = {'status': 'complete', 'completed_utc': datetime.now(timezone.utc).isoformat(),
                'seconds': time.monotonic()-started, 'input_sha256': bindings,
                'output_sha256': {p.name: sha(p) for p in sorted(OUT.iterdir())},
                'worker_sha256': sha(Path(__file__)), 'pid': os.getpid(),
                'new_scores_or_bootstrap_draws_computed': False,
                'manual_visual_review_pending': True, 'final_test_queries_used': False}
    (OUT/'complete.json').write_text(json.dumps(complete, indent=2)+'\n')
    print(json.dumps({'figures': str(OUT), 'seconds': complete['seconds']}), flush=True)


if __name__ == '__main__':
    run()
