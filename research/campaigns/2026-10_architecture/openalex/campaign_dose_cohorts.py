"""Read-only cohort and continuity tracking for every constant-dose checkpoint."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import time

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np

from common import ROOT, disk_guard, sha256, write_json
from continuity_validation import continuity, exhaustive_witnesses
from score_validation import map_recall
from local_placement_probe import BUDGETS

CAMPAIGN = ROOT / 'research/fidelity-20261017'
OUT = CAMPAIGN / 'dose-cohorts-v1'
FIELDS = ['field', 'decade', 'type']


def read(path):
    return json.loads(path.read_text())


def cohort_summary(values, labels):
    result, macro = {}, {}
    for field, field_labels in labels.items():
        groups, included, weighted = {}, [], np.zeros(values.shape[1], dtype=np.float64)
        for label in np.unique(field_labels):
            mask = field_labels == label
            count = int(mask.sum())
            mean = values[mask].mean(axis=0)
            weighted += count * mean
            groups[str(label)] = {'queries': count, 'included_in_macro': count >= 20,
                                  'means': mean.tolist()}
            if count >= 20:
                included.append(mean)
        np.testing.assert_allclose(weighted / len(values), values.mean(axis=0), rtol=0, atol=1e-14)
        result[field] = groups
        macro[field] = np.mean(included, axis=0).tolist()
    return result, macro


def inputs(plan):
    truth = ROOT / 'validation/source-truth'
    if sha256(truth / 'complete.json') != plan['truth_receipt_sha256']:
        raise ValueError('Source truth changed')
    receipt = read(truth / 'complete.json')
    if receipt['status'] != 'complete' or receipt['final_test_queries_used']:
        raise ValueError('Unqualified development truth')
    arrays = []
    for name in ['offsets.u64.npy', 'reference_indices.u32.npy', 'mass.f64.npy']:
        if sha256(truth / name) != receipt['files'][name]['sha256']:
            raise ValueError('Changed truth array')
        arrays.append(np.load(truth / name))
    metadata_path = ROOT / 'validation/query-metadata.json'
    source_ids = ROOT / 'candidate-pool/source_rows.u32.npy'
    if (sha256(metadata_path) != plan['query_metadata_sha256'] or
            sha256(source_ids) != plan['source_rows_sha256']):
        raise ValueError('Changed query identity inputs')
    metadata = read(metadata_path)
    if [row['store_row'] for row in metadata] != list(range(250000, 255000)):
        raise ValueError('Invalid query store identities')
    np.testing.assert_array_equal([row['row'] for row in metadata],
                                 np.load(source_ids, mmap_mode='r')[250000:255000])
    labels = {field: np.array([row[field] or 'unknown' for row in metadata]) for field in FIELDS}
    return arrays, labels


def analyze(dimension, updates, truth, labels, plan):
    destination = OUT / f'{dimension}d/u{updates:07d}'
    if (destination / 'complete.json').exists():
        result = read(destination / 'complete.json')
        if (result['contract_sha256'] != sha256(OUT / 'contract.json') or
                sha256(destination / 'continuity.f64.npy') != result['continuity_sha256']):
            raise ValueError('Changed completed monitoring result')
        return result
    if updates == 30000:
        parent = ROOT / 'research/local-fidelity-v1/dose'
        folder = parent / f'dose30k-{dimension}d'
        score_path = parent / 'comparison.json'
        if sha256(score_path) != plan['baseline_comparison_sha256']:
            raise ValueError('Changed baseline comparison')
        score = read(score_path)['results'][f'dose30k-{dimension}d']
        recall_path = parent / f'dose30k-{dimension}d-recall.f64.npy'
    else:
        folder = CAMPAIGN / f'dose/constant-{dimension}d/u{updates:07d}'
        score_path = folder / 'score.json'
        if not score_path.exists():
            return None
        score = read(score_path)
        if (score['status'] != 'complete' or score['final_test_queries_used'] or
                score['budgets'] != BUDGETS or score['truth_sha256'] != plan['truth_receipt_sha256'] or
                score['binding']['fit_receipt_sha256'] != sha256(folder / 'complete.json') or
                score['binding']['dimension'] != dimension or score['binding']['total_updates'] != updates):
            raise ValueError('Unqualified checkpoint recall')
        recall_path = folder / 'recall.f64.npy'
    fit = read(folder / 'complete.json')
    if fit['status'] != 'complete' or fit['dimension'] != dimension or fit['final_test_queries_used']:
        raise ValueError('Unqualified checkpoint coordinates')
    if updates != 30000 and (fit['campaign_contract_sha256'] != plan['campaign_contract_sha256'] or
                            fit['worker_sha256'] != plan['dose_worker_sha256'] or fit['completed_total'] != updates):
        raise ValueError('Wrong constant-dose trajectory')
    coordinate_path = folder / 'evaluation.f32.npy'
    if sha256(coordinate_path) != fit['files'][coordinate_path.name] or sha256(recall_path) != score['recall_sha256']:
        raise ValueError('Changed coordinates or per-query recall')
    points, recall = np.load(coordinate_path), np.load(recall_path)
    if (points.shape != (255000, dimension) or recall.shape != (5000, 8) or
            not np.isfinite(points).all() or not np.isfinite(recall).all() or
            np.any(recall < 0) or np.any(recall > 1 + 1e-12)):
        raise ValueError('Unexpected panel dimensions')
    np.testing.assert_allclose(recall.mean(axis=0), score['recall'], atol=1e-14, rtol=0)
    started = time.monotonic()
    baseline_replay = None
    if updates == 30000:
        replay, _ = map_recall(points[:250000], points[250000:], *truth, 15, BUDGETS)
        np.testing.assert_array_equal(replay, recall)
        baseline_replay = 'All5000x8 per-query values exactly reproduced with current source truth and scorer'
    values, diagnostic = continuity(points[:250000], points[250000:], *truth)
    witnesses = exhaustive_witnesses(points[:250000], points[250000:], *truth, values)
    metrics = np.column_stack([recall, values])
    groups, macro = cohort_summary(metrics, labels)
    for field in FIELDS:
        np.testing.assert_allclose(macro[field][:8], score['cohort_macro'][field], rtol=0, atol=1e-14)
    destination.mkdir(parents=True, exist_ok=False)
    np.save(destination / 'continuity.f64.npy', values)
    result = {'status': 'complete', 'created_utc': datetime.now(timezone.utc).isoformat(),
        'contract_sha256': sha256(OUT / 'contract.json'), 'dimension': dimension, 'total_updates': updates,
        'metrics': [f'B{budget}' for budget in BUDGETS] + ['continuity'],
        'global_means': metrics.mean(axis=0).tolist(), 'cohort_macro': macro, 'cohorts': groups,
        'source_folder': str(folder), 'fit_receipt_sha256': sha256(folder / 'complete.json'),
        'score_receipt_sha256': sha256(score_path), 'coordinate_sha256': sha256(coordinate_path),
        'recall_sha256': sha256(recall_path), 'continuity_sha256': sha256(destination / 'continuity.f64.npy'),
        'continuity_diagnostic': diagnostic, 'exhaustive_witnesses': witnesses,
        'baseline_recall_replay': baseline_replay, 'original_cohort_macros_reproduced': True,
        'weighted_cohort_means_reproduce_global': True, 'seconds': time.monotonic() - started,
        'final_test_queries_used': False, 'code_sha256': sha256(Path(__file__))}
    if updates != 30000:
        baseline = read(OUT / f'{dimension}d/u0030000/complete.json')
        result['delta_from_30k'] = (np.array(result['global_means']) - baseline['global_means']).tolist()
        result['cohort_deltas_from_30k'] = {field: {
            label: (np.array(row['means']) - baseline['cohorts'][field][label]['means']).tolist()
            for label, row in groups[field].items()} for field in FIELDS}
    write_json(destination / 'complete.json', result)
    print(json.dumps({'scored': str(destination), 'means': result['global_means']}), flush=True)
    return result


def render():
    data = {str(d): [read(p) for p in sorted((OUT / f'{d}d').glob('u*/complete.json'))] for d in [2, 3]}
    write_json(OUT / 'summary.json', {'status': 'development_tracking',
        'updated_utc': datetime.now(timezone.utc).isoformat(), 'dimensions': data,
        'scope': 'All available constant-dose milestones; unweighted macros use groups with>=20 queries; no significance or seed uncertainty claim',
        'final_test_queries_used': False})
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), layout='constrained')
    colors = {'overall': '#222222', 'field': '#007b7f', 'decade': '#b06f19', 'type': '#7550ab'}
    for row, dimension in enumerate([2, 3]):
        records = data[str(dimension)]
        if not records:
            continue
        x = [r['total_updates'] for r in records]
        for column, (index, label) in enumerate([(0, 'Recovery within15'), (7, 'Recovery within2,000'), (8, 'Continuity')]):
            ax = axes[row, column]
            for field, color in colors.items():
                y = [r['global_means'][index] if field == 'overall' else r['cohort_macro'][field][index] for r in records]
                ax.plot(x, y, 'o-', color=color, label='Overall' if field == 'overall' else f'{field.title()} macro', markersize=4)
            ax.set_title(f'{dimension}D · {label}')
            ax.set_xscale('log')
            ax.set_xlim(27000, 1100000)
            ax.set_xticks([30000, 100000, 300000, 1000000], ['30K', '100K', '300K', '1M'])
            ax.yaxis.set_major_formatter(PercentFormatter(1))
            ax.set_xlabel('Total successful updates')
            ax.grid(alpha=.2)
            ax.spines[['top', 'right']].set_visible(False)
            if column == 0:
                ax.legend(frameon=False, fontsize=8)
    fig.suptitle('OpenAlex2M: overall gains and cohort averages as training continues')
    fig.supxlabel('5K reused development queries · 250K references · one fitted trajectory per dimension · descriptive tracking', fontsize=10)
    for extension in ['png', 'svg']:
        tmp = OUT / f'macro-curves.tmp.{extension}'
        fig.savefig(tmp, dpi=160)
        tmp.replace(OUT / f'macro-curves.{extension}')
    plt.close(fig)
    if any(not data[str(d)] for d in [2, 3]):
        return
    latest = {d: data[str(d)][-1] for d in [2, 3]}
    names = sorted([name for name, record in latest[2]['cohorts']['field'].items() if record['included_in_macro']],
                   key=lambda name: latest[2]['cohorts']['field'][name]['queries'], reverse=True)
    fig, axes = plt.subplots(1, 2, figsize=(14, 10), sharey=True, layout='constrained')
    y = np.arange(len(names))
    for dimension, ax in zip([2, 3], axes):
        record = latest[dimension]
        baseline = data[str(dimension)][0]
        for index, offset, color, label in [(0, -.14, '#007b7f', 'Within15'), (7, .14, '#7550ab', 'Within2,000')]:
            difference = [100 * (record['cohorts']['field'][name]['means'][index] - baseline['cohorts']['field'][name]['means'][index]) for name in names]
            ax.scatter(difference, y + offset, color=color, label=label, s=24)
        ax.set_title(f"{dimension}D: {record['total_updates']//1000}K versus30K")
        ax.axvline(0, color='#777777', linewidth=1)
        ax.set_xlabel('Recall difference, percentage points')
        ax.set_yticks(y, [f"{name} (n={record['cohorts']['field'][name]['queries']})" for name in names], fontsize=8)
        ax.grid(axis='x', alpha=.2)
        ax.spines[['top', 'right']].set_visible(False)
        ax.legend(frameon=False, loc='lower right')
    axes[0].invert_yaxis()
    fig.suptitle('OpenAlex2M: field-level changes at the latest available checkpoint')
    fig.supxlabel('Groups with>=20 queries · descriptive point differences · small cohorts are noisy · dimensions may be at different doses', fontsize=10)
    for extension in ['png', 'svg']:
        tmp = OUT / f'latest-field-differences.tmp.{extension}'
        fig.savefig(tmp, dpi=160)
        tmp.replace(OUT / f'latest-field-differences.{extension}')
    plt.close(fig)


def run(watch):
    plan = read(OUT / 'contract.json')
    if sha256(Path(__file__)) != plan['worker_sha256'] or sha256(Path(__file__).with_name('continuity_validation.py')) != plan['continuity_worker_sha256']:
        raise ValueError('Changed registered metric code')
    truth, labels = inputs(plan)
    deadline = datetime.fromisoformat(plan['deadline_utc'].replace('Z', '+00:00')).timestamp()
    failures = []
    while time.time() < deadline:
        disk_guard(ROOT)
        available = next(int(line.split()[1]) * 1024 for line in Path('/proc/meminfo').read_text().splitlines()
                         if line.startswith('MemAvailable:'))
        if available < 16 * 2**30:
            raise MemoryError('Host memory floor prevents cohort refresh')
        changed = False
        for dimension in [2, 3]:
            for updates in plan['milestones']:
                output = OUT / f'{dimension}d/u{updates:07d}/complete.json'
                name = f'{dimension}d/{updates}'
                if output.exists() or any(item['snapshot'] == name for item in failures):
                    continue
                try:
                    changed |= analyze(dimension, updates, truth, labels, plan) is not None
                except Exception as exc:
                    failures.append({'snapshot': name, 'error': repr(exc)})
        if changed or not (OUT / 'summary.json').exists():
            render()
        write_json(OUT / 'progress.json', {'status': 'watching' if watch else 'scanned',
            'updated_utc': datetime.now(timezone.utc).isoformat(), 'pid': os.getpid(), 'failures': failures})
        if not watch:
            return
        time.sleep(min(30, max(0, deadline - time.time())))
    write_json(OUT / 'progress.json', {'status': 'deadline_reached', 'failures': failures})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--watch', action='store_true')
    run(parser.parse_args().watch)
