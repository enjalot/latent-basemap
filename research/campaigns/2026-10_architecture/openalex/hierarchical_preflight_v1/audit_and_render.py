"""Independently reconstruct window diagnostics using sparse incidence matrices."""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import resource
import time

os.environ['CUDA_VISIBLE_DEVICES'] = ''
for name in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']:
    os.environ[name] = '4'
import numpy as np
from scipy.sparse import coo_matrix
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from threadpoolctl import threadpool_limits

C = Path('/data/openalex-denseon/20261012T073823Z/research/fidelity-20261017')
S = C / 'hierarchical-preflight-v1'
T = C / 'training-generalization-v1'


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read(path):
    return json.loads(path.read_text())


def run():
    started = time.monotonic()
    def guard():
        available = int(next(s.split()[1] for s in Path('/proc/meminfo').read_text().splitlines()
                             if s.startswith('MemAvailable:'))) * 1024
        disk = os.statvfs(S)
        assert disk.f_bavail * disk.f_frsize >= 150.5 * 2**30
        assert available >= 16 * 2**30
        assert resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024 <= 4 * 2**30
        assert time.monotonic() - started < 300 and time.time() < 1792283127
    guard()
    assert not (S / 'independent-audit.json').exists()
    terminal = read(S / 'terminal.json')
    assert terminal['status'] == 'complete'
    assert sha(S / 'sideprobe-audit.json') == terminal['sideprobe_audit_sha256']
    assert sha(S / 'training-coverage.json') == terminal['training_coverage_sha256']
    result = read(S / 'training-coverage.json')
    selected = np.load(T / 'training_query_indices.u32.npy')
    offsets = np.array(np.load(T / 'offsets.u64.npy', mmap_mode='r')[:513])
    indices = np.array(np.load(T / 'truth_indices.u32.npy', mmap_mode='r')[:int(offsets[-1])])
    mass = np.array(np.load(T / 'truth_mass.f64.npy', mmap_mode='r')[:int(offsets[-1])])
    mask = np.ones(2000000, bool); mask[selected] = False
    source_neighbors = np.flatnonzero(mask)[indices]
    relevant = np.unique(np.concatenate([selected, source_neighbors]))
    qlookup = np.searchsorted(relevant, selected)
    nnlookup = np.searchsorted(relevant, source_neighbors)
    audit = {}
    with threadpool_limits(limits=4):
        for d in [2, 3]:
            points = np.asarray(np.load(T / f'native-{d}d-training.f32.npy'), dtype=np.float64)
            windows = np.load(S / f'windows-{d}d.u32.npy')
            centers = np.load(S / f'centers-{d}d.f64.npy')
            assert sha(S / f'windows-{d}d.u32.npy') == result['dimensions'][str(d)]['windows_sha256']
            assert windows.shape == (128, 47059) and windows.max() < 2000000
            assert all(len(np.unique(w)) == len(w) for w in windows)
            distances = np.sum((points[relevant, None, :] - centers[None, :, :]) ** 2, axis=2)
            for size in [6000, 47059]:
                guard()
                part = windows[:, :size]
                matrix = coo_matrix((np.ones(part.size, dtype=np.int8),
                                     (part.ravel(), np.repeat(np.arange(128), size))),
                                    shape=(2000000, 128)).tocsr()
                counts = np.diff(matrix.indptr)
                belongs = matrix[relevant].toarray().astype(bool)
                owners = np.where(np.any(belongs, axis=1), np.argmin(np.where(belongs, distances, np.inf), axis=1), -1)
                expected = np.empty((512, 4))
                for qi, q in enumerate(qlookup):
                    a, b = int(offsets[qi]), int(offsets[qi + 1])
                    nn = nnlookup[a:b]
                    shared = np.any(belongs[nn] & belongs[q], axis=1)
                    in_owner = belongs[nn, owners[q]] if owners[q] >= 0 else np.zeros(len(nn), bool)
                    same = (owners[q] >= 0) & (owners[nn] == owners[q])
                    expected[qi] = [np.sum(mass[a:b] * indicator) / 15 for indicator in
                                    [shared, in_owner, same, in_owner & ~same]]
                saved = np.load(S / f'coverage-{d}d-m{size}.f64.npy')
                np.testing.assert_allclose(expected, saved, atol=1e-15, rtol=0)
                record = result['dimensions'][str(d)]['windows'][str(size)]
                assert sha(S / f'coverage-{d}d-m{size}.f64.npy') == record['per_query_sha256']
                assert float(np.mean(counts > 0)) == record['all_training_anchor_coverage']
                assert float(np.mean(counts > 1)) == record['all_training_anchor_overlap_fraction']
                assert int(np.count_nonzero(counts[selected])) == record['covered_query_count']
                np.testing.assert_allclose(expected.mean(0), list(record['source_mass_means'].values()), atol=1e-15, rtol=0)
                audit[f'{d}d-m{size}'] = {'all512_query_source_memberships_replayed': True,
                    'all2M_anchor_coverage_counts_replayed': True,
                    'max_absolute_difference': float(np.max(abs(expected - saved)))}
                del matrix, counts, belongs, owners
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.7))
    labels, cover, segments = [], [], []
    for d in [2, 3]:
        for size in [6000, 47059]:
            record = result['dimensions'][str(d)]['windows'][str(size)]
            labels.append(f'{d}D\n{size:,} per window')
            cover.append(record['all_training_anchor_coverage'] * 100)
            val = record['source_mass_means']
            segments.append([val['same_owner'], val['inside_owner_but_different_owner'],
                             val['any_shared_window'] - val['inside_query_owner_window'],
                             1 - val['any_shared_window']])
    x = np.arange(4)
    axes[0].bar(x, cover, color=['#96c4d9', '#267fa5', '#a3cbb1', '#3b8758'])
    for i, v in enumerate(cover):
        axes[0].text(i, v + 1.8, f'{v:.2f}%', ha='center', fontsize=10)
    axes[0].set_title('Training anchors included in at least one window')
    axes[0].set_ylabel('Share of all 2M training anchors (%)')
    axes[0].set_ylim(0, 110)
    segments = np.asarray(segments) * 100
    bottom = np.zeros(4)
    for i, (name, color) in enumerate([
        ('Same chosen window', '#267fa5'), ('Inside query window; different assignment', '#df9b48'),
        ('Another window shared', '#89b8a0'), ('No shared window', '#d6d6d6')]):
        axes[1].bar(x, segments[:, i], bottom=bottom, label=name, color=color)
        bottom += segments[:, i]
    axes[1].set_title('Where the sampled source top-15 neighbors fall')
    axes[1].set_ylabel('Source-neighbor mass across 512 training queries (%)')
    axes[1].set_ylim(0, 110)
    axes[1].legend(loc='upper center', bbox_to_anchor=(.5, -.19), ncol=1, frameon=False, fontsize=8.5)
    for axis in axes:
        axis.set_xticks(x, labels)
        axis.spines[['top', 'right']].set_visible(False)
        axis.grid(axis='y', alpha=.18)
        axis.set_axisbelow(True)
    fig.suptitle('Window coverage before local refinement: 128 fixed training-only centers', fontsize=13)
    fig.text(.015, .015, 'Descriptive diagnostic. No new layout fitted; no development-quality selection. Co-window mass is not final-map recall.', fontsize=9)
    fig.subplots_adjust(bottom=.28, top=.86, wspace=.25)
    for suffix in ['png', 'svg']:
        fig.savefig(S / f'window-coverage.{suffix}', dpi=180)
    plt.close(fig)
    report = {'status': 'passed', 'completed_utc': datetime.now(timezone.utc).isoformat(),
        'terminal_sha256': sha(S / 'terminal.json'), 'worker_sha256': sha(Path(__file__)),
        'independent_method': 'sparse incidence matrix, masked center-distance argmin, explicit weighted Boolean memberships',
        'cases': audit, 'seconds': time.monotonic() - started,
        'maximum_rss_gib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024 / 2**30,
        'figures': {suffix: sha(S / f'window-coverage.{suffix}') for suffix in ['png', 'svg']},
        'GPU_used': False, 'final_test_queries_used': False}
    guard()
    (S / 'independent-audit.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report))


if __name__ == '__main__':
    run()
