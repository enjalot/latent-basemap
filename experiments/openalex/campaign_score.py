"""Independent CPU validation queue and live dose curves; sealed test stays unused."""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import time
import numpy as np
from scipy.spatial import cKDTree
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

from common import ROOT, disk_guard, sha256, write_json
from score_validation import map_recall, query_metadata
from local_placement_probe import BUDGETS, mean_place, mode_place
from summarize_local_fidelity import exhaustive_witnesses

CAMPAIGN = ROOT / 'research/fidelity-20261017'


def evaluate(points, destination, binding):
    truth = ROOT / 'validation/source-truth'
    receipt = json.loads((truth / 'complete.json').read_text())
    if receipt['status'] != 'complete' or receipt['final_test_queries_used']:
        raise ValueError('Invalid validation truth')
    arrays = []
    for name in ['offsets.u64.npy', 'reference_indices.u32.npy', 'mass.f64.npy']:
        if sha256(truth / name) != receipt['files'][name]['sha256']:
            raise ValueError('Changed truth')
        arrays.append(np.load(truth / name))
    if points.shape[0] != 255000 or not np.isfinite(points).all():
        raise ValueError('Invalid validation coordinates')
    values, ties = map_recall(points[:250000], points[250000:], *arrays, 15, BUDGETS)
    witnesses = exhaustive_witnesses(points, *arrays, values)
    metadata = query_metadata(ROOT)
    macros = {}
    for field in ['field', 'decade', 'type']:
        labels = np.array([row[field] or 'unknown' for row in metadata])
        groups = [values[labels == label].mean(axis=0) for label in np.unique(labels)
                  if np.count_nonzero(labels == label) >= 20]
        macros[field] = np.mean(groups, axis=0).tolist()
    np.save(destination / 'recall.f64.npy', values)
    result = {'status': 'complete', 'binding': binding, 'budgets': BUDGETS, 'source_k': 15,
        'queries': 5000, 'references': 250000, 'recall': values.mean(axis=0).tolist(),
        'cohort_macro': macros, 'boundary_ties': ties, 'exhaustive_witnesses': witnesses,
        'unique_reference_positions': len(np.unique(points[:250000], axis=0)),
        'truth_sha256': sha256(truth / 'complete.json'),
        'recall_sha256': sha256(destination / 'recall.f64.npy'),
        'scored_utc': datetime.now(timezone.utc).isoformat(), 'final_test_queries_used': False,
        'interpretation': 'Development checkpoint tracking; not an independent final test or full125M recall'}
    write_json(destination / 'score.json', result)
    print(json.dumps({'scored': str(destination), 'recall': result['recall']}), flush=True)


def dose(snapshot):
    receipt = json.loads((snapshot / 'complete.json').read_text())
    path = snapshot / 'evaluation.f32.npy'
    if receipt['status'] != 'complete' or sha256(path) != receipt['files'][path.name]:
        raise ValueError('Invalid dose projection')
    evaluate(np.load(path), snapshot, {'type': 'dose', 'dimension': receipt['dimension'],
        'total_updates': receipt['completed_total'], 'fit_receipt_sha256': sha256(snapshot / 'complete.json')})


def tsne(snapshot):
    receipt = json.loads((snapshot / 'complete.json').read_text())
    if receipt['status'] != 'complete' or sha256(snapshot / 'anchors.f32.npy') != receipt['coordinate_sha256']:
        raise ValueError('Invalid t-SNE anchor positions')
    old = ROOT / 'research/local-fidelity-v1/placement'
    search = json.loads((old / 'search-complete.json').read_text())
    for name, digest in search['files'].items():
        if sha256(old / name) != digest:
            raise ValueError('Changed shared anchor neighbors')
    anchors = np.load(snapshot / 'anchors.f32.npy')
    spacing = cKDTree(anchors.astype(np.float64)).query(anchors.astype(np.float64), k=2, workers=4)[0][:, 1]
    bandwidth = 2 * float(np.median(spacing))
    nearest = np.load(old / 'nearest.u32.npy', mmap_mode='r')
    similarity = np.load(old / 'cosine.f32.npy', mmap_mode='r')
    for rule in ['mean10_tau001', 'mode30_tau005_nojitter']:
        destination = snapshot / rule
        if (destination / 'score.json').exists():
            continue
        destination.mkdir(exist_ok=True)
        points = np.empty((255000, anchors.shape[1]), dtype=np.float32)
        for begin in range(0, len(points), 512):
            end = min(begin + 512, len(points))
            points[begin:end] = (mean_place(similarity[begin:end], nearest[begin:end], anchors)
                if rule.startswith('mean') else mode_place(similarity[begin:end], nearest[begin:end], anchors, bandwidth))
        np.save(destination / 'evaluation.f32.npy', points)
        evaluate(points, destination, {'type': 'tsne', 'dimension': receipt['dimension'],
            'perplexity': receipt['perplexity'], 'seed': receipt['seed'],
            'iterations': receipt['completed_iterations'], 'rule': rule, 'bandwidth': bandwidth,
            'coordinates_sha256': sha256(destination / 'evaluation.f32.npy'),
            'fit_receipt_sha256': sha256(snapshot / 'complete.json')})
    write_json(snapshot / 'scoring-complete.json', {'status': 'complete', 'final_test_queries_used': False})


def curves():
    initial = json.loads((ROOT / 'research/local-fidelity-v1/dose/comparison.json').read_text())
    provider = json.loads((ROOT / 'validation/local-recall-4m/complete.json').read_text())['results']['provider']['recall']
    data = {}
    for dimension in [2, 3]:
        rows = [{'total_updates': 15000, 'recall': initial['results'][f'uniform-2000000-{dimension}d']['recall']},
                {'total_updates': 30000, 'recall': initial['results'][f'dose30k-{dimension}d']['recall']}]
        for p in sorted((CAMPAIGN / 'dose' / f'constant-{dimension}d').glob('u*/score.json')):
            result = json.loads(p.read_text())
            rows.append({'total_updates': result['binding']['total_updates'], 'recall': result['recall'],
                         'score': str(p), 'scored_utc': result['scored_utc']})
        data[str(dimension)] = rows
    write_json(CAMPAIGN / 'dose-curves.json', {'updated_utc': datetime.now(timezone.utc).isoformat(),
        'budgets': BUDGETS, 'dimensions': data, 'provider': provider[:len(BUDGETS)],
        'final_test_queries_used': False})
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout='constrained')
    for row, dimension in enumerate([2, 3]):
        records = data[str(dimension)]
        x = [r['total_updates'] for r in records]
        y = np.array([r['recall'] for r in records])
        tight, wider = axes[row]
        tight.plot(x, y[:, 0], 'o-', color='#007b7f', label='2M training, constant learning rate')
        tight.axhline(provider[0], color='#a76713', linestyle='--', label='Supplied 2D atlas')
        tight.set_ylim(0, max(.20, float(y[:, 0].max()) * 1.2))
        tight.set_title(f'{dimension}D: recovery within 15 map points')
        for i, color, label in [(4, '#6843af', 'Within 250'), (7, '#007b7f', 'Within 2,000')]:
            wider.plot(x, y[:, i], 'o-', color=color, label=label)
            wider.axhline(provider[i], color=color, alpha=.6, linestyle='--', label=f'Atlas: {label.lower()}')
        wider.set_ylim(.2, .85)
        wider.set_title(f'{dimension}D: wider recovery')
        for ax in [tight, wider]:
            ax.set_xscale('log'); ax.set_xlim(14000, 1100000)
            ax.set_xticks([15000, 30000, 100000, 300000, 1000000], ['15K', '30K', '100K', '300K', '1M'])
            ax.yaxis.set_major_formatter(PercentFormatter(1))
            ax.grid(alpha=.2); ax.spines[['top', 'right']].set_visible(False)
            ax.legend(frameon=False, fontsize=8, loc='lower right')
            ax.set_xlabel('Total successful optimizer updates')
            ax.set_ylabel('Source top-15 recovered')
    fig.suptitle('OpenAlex 2M: fidelity as training continues')
    fig.supxlabel('5K development queries · 250K shared references · final test sealed · one fitted seed', fontsize=10)
    for suffix in ['png', 'svg']:
        tmp = CAMPAIGN / f'dose-curves.tmp.{suffix}'
        fig.savefig(tmp, dpi=160)
        tmp.replace(CAMPAIGN / f'dose-curves.{suffix}')
    plt.close(fig)


def run():
    campaign = json.loads((CAMPAIGN / 'contract.json').read_text())
    deadline = datetime.fromisoformat(campaign['deadline_utc'].replace('Z', '+00:00')).timestamp()
    failed = set()
    curves()
    while time.time() < deadline:
        disk_guard(ROOT)
        jobs = [(p.parent, dose, 'score.json') for p in (CAMPAIGN / 'dose').glob('constant-*/u*/complete.json')]
        jobs += [(p.parent, tsne, 'scoring-complete.json') for p in (CAMPAIGN / 'tsne').glob('*/i*/complete.json')]
        changed = False
        for directory, function, done in sorted(jobs, key=lambda j: str(j[0])):
            if (directory / done).exists() or str(directory) in failed:
                continue
            try:
                function(directory)
                changed = True
            except Exception as exc:
                failed.add(str(directory))
                write_json(directory / 'scoring-error.json', {'error': repr(exc), 'status': 'failed',
                    'updated_utc': datetime.now(timezone.utc).isoformat()})
                print(json.dumps({'scoring_error': str(directory), 'error': repr(exc)}), flush=True)
        if changed:
            curves()
        write_json(CAMPAIGN / 'scoring-progress.json', {'status': 'watching', 'pid': os.getpid(),
            'failed_snapshots': sorted(failed), 'updated_utc': datetime.now(timezone.utc).isoformat()})
        time.sleep(5)
    write_json(CAMPAIGN / 'scoring-progress.json', {'status': 'deadline_reached', 'failed_snapshots': sorted(failed),
        'updated_utc': datetime.now(timezone.utc).isoformat()})


if __name__ == '__main__':
    run()
