"""Score actual fitted anchors and fixed unseen placements against common references."""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''
import gc
import sys
import traceback
import numpy as np
from threadpoolctl import threadpool_limits
from diagnostic_common import *

sys.path.insert(0, str(C / 'priority-code-v1'))
from score_validation import map_recall
from local_placement_probe import mode_place
sys.path.insert(0, str(C / 'training-generalization-code-v1'))
from training_generalization_checks import map_witnesses, qualifications


def render(records):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    colors = {'native': '#666666', 'refined': '#137a8b', 'pca-tsne': '#c56b24'}
    labels = {'native': 'Native 300K', 'refined': 'Short t-SNE + affine', 'pca-tsne': 'PCA t-SNE 2250 + mode'}
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True, sharey=True)
    for dimension in [2, 3]:
        for column, group in enumerate(['training', 'unseen']):
            ax = axes[dimension - 2, column]
            for kind in ['native', 'refined', 'pca-tsne']:
                row = records[f'{kind}-{dimension}d']
                ax.plot(BUDGETS, np.asarray(row[f'{group}_recall']) * 100,
                        'o-', color=colors[kind], label=labels[kind], markersize=4)
            ax.set(xscale='log', ylim=(0, 100), title=f'{dimension}D · {group} queries (512)',
                   xlabel='Map neighbors inspected', ylabel='Source top-15 recovered (%)')
            ax.set_xticks([15, 250, 2000, 16000], ['15', '250', '2,000', '16,000'])
            ax.grid(alpha=.2)
            ax.legend(fontsize=8, loc='upper left')
    fig.suptitle('Fixed layouts on the same 1,999,488 training references')
    fig.text(.5, .018, 'Training queries participated in fitting. Unseen queries use saved placement. Descriptive; no final-test evidence.',
             ha='center', fontsize=9)
    fig.tight_layout(rect=(0, .045, 1, .96))
    for ext in ['png', 'svg']:
        fig.savefig(STUDY / f'anchor-unseen-recovery.{ext}', dpi=160)
    plt.close(fig)


def run():
    started = time.monotonic()
    if (STUDY / 'summary.json').exists() or (STUDY / 'scores').exists():
        raise FileExistsError('Preserve completed or partial diagnostic')
    plan, execution = read(STUDY / 'contract.json'), read(STUDY / 'execution.json')
    assert sha(STUDY / 'contract.json') == execution['contract_sha256']
    for folder, digest in {str(CODE): execution['manifest_sha256'], **plan['dependencies']}.items():
        assert sha(Path(folder) / 'manifest.json') == digest
        for name, expected in read(Path(folder) / 'manifest.json').items():
            assert sha(Path(folder) / name) == expected
    for path, digest in plan['input_sha256'].items():
        guard(started)
        assert sha(path) == digest, path
    assert plan['cases'] == cases() and plan['budgets'] == BUDGETS
    fixture = qualifications()
    selected = np.load(TRAIN / 'training_query_indices.u32.npy')
    dev = np.load(TRAIN / 'development_query_indices.u32.npy')
    anchors = np.load(GRAPH / 'store_rows.u32.npy')
    mask = np.ones(2000000, bool)
    mask[selected] = False
    assert len(selected) == len(dev) == 512 and mask.sum() == 1999488
    refs = np.load(TRAIN / 'reference_store_rows.u32.npy')
    queries = np.load(TRAIN / 'query_store_rows.u32.npy')
    np.testing.assert_array_equal(anchors[mask], refs)
    np.testing.assert_array_equal(anchors[selected], queries[:512])
    np.testing.assert_array_equal(250000 + dev, queries[512:])
    np.testing.assert_array_equal(np.load(C / 'density-2m-v1/query_store_rows.u32.npy')[dev], queries[512:])
    assert np.all(anchors >= 260000) and len(np.unique(anchors)) == 2000000
    assert np.intersect1d(refs, queries).size == 0 and np.all(queries[512:] < 255000)
    offsets = np.load(TRAIN / 'offsets.u64.npy')
    truth = np.load(TRAIN / 'truth_indices.u32.npy')
    mass = np.load(TRAIN / 'truth_mass.f64.npy')
    assert len(offsets) == 1025 and offsets[-1] == len(truth) == len(mass)
    assert truth.max() < len(refs) and np.isfinite(mass).all()
    for a, b in zip(offsets[:-1], offsets[1:]):
        np.testing.assert_allclose(mass[int(a):int(b)].sum(), 15, atol=1e-12, rtol=0)
    nearest = np.load(SEARCH / 'nearest.u32.npy', mmap_mode='r')[2000000 + dev]
    similarity = np.load(SEARCH / 'cosine.f32.npy', mmap_mode='r')[2000000 + dev]
    assert nearest.shape == similarity.shape == (512, 30) and nearest.max() < 2000000
    cap = module('diagnostic_totalcap', C / 'affine-totalcap-3d200-code-v1/totalcap.py')
    (STUDY / 'scores').mkdir()
    records, witnesses = {}, {}
    for row in cases():
        guard(started)
        case_start = time.monotonic()
        name, dimension, kind = row['name'], row['dimension'], row['kind']
        points = np.load(row['anchors'])
        assert points.shape == (2000000, dimension) and np.isfinite(points).all()
        replay = {}
        if kind == 'native':
            query_positions = np.load(row['queries'])
            np.testing.assert_array_equal(query_positions[:512], points[selected])
        else:
            saved = np.load(row['queries'], mmap_mode='r')
            assert saved.shape == (2005000, dimension)
            unseen = np.array(saved[2000000 + dev])
            if kind == 'refined':
                native = np.load(TRAIN / f'native-{dimension}d-training.f32.npy').astype(np.float64)
                initial = np.load(row['initial'])
                scale = read(row['parent_contract'])['scale']
                np.testing.assert_allclose(initial, (native - native.mean(0)) * scale, atol=1e-12, rtol=0)
                displacement = (points - initial) / scale
                framed = native + displacement
                frame_error = float(np.max(np.abs(framed - (points / scale + native.mean(0)))))
                assert frame_error < 1e-12
                affine = module(f'diagnostic_affine_{dimension}', C / (
                    'affine-bounded-code-v1' if dimension == 2 else 'affine-bounded-3d200-code-v1') / 'affine_displacement.py')
                direct = np.array(np.load(row['direct'], mmap_mode='r')[2000000 + dev])
                proposed, _ = affine.affine_displacement(direct, native, displacement, nearest, similarity, .1)
                if dimension == 3:
                    proposed, _ = cap.totalcap(direct, proposed)
                else:
                    assert np.max(np.linalg.norm(proposed.astype(np.float64) - direct, axis=1)) <= 5
                np.testing.assert_allclose(proposed, unseen, atol=2e-6, rtol=1e-7)
                replay = {'all512_affine_placements_checked': True,
                          'maximum_query_error': float(np.max(np.abs(proposed - unseen))),
                          'anchor_frame_maximum_error': frame_error}
                points = framed
                del native, initial, displacement, framed, direct, proposed
            else:
                placed = read(row['query_receipt'])
                proposed = mode_place(similarity, nearest, points, placed['bandwidth'])
                np.testing.assert_array_equal(proposed, unseen)
                replay = {'all512_mode_placements_bit_identical': True, 'maximum_query_error': 0.}
            query_positions = np.concatenate([points[selected], unseen])
        reference = points[mask]
        values, ties = map_recall(reference, query_positions, offsets, truth, mass, 15, BUDGETS)
        metric_audit = map_witnesses(reference, query_positions, offsets, truth, mass, values, BUDGETS)
        if kind == 'native':
            np.testing.assert_array_equal(values, np.load(TRAIN / f'native-{dimension}d-recall.f64.npy'))
        result_path = STUDY / 'scores' / f'{name}-recall.f64.npy'
        np.save(result_path, values)
        baseline = np.load(TRAIN / f'native-{dimension}d-recall.f64.npy')
        record = {'name': name, 'dimension': dimension, 'kind': kind, 'budgets': BUDGETS,
                  'training_recall': values[:512].mean(0).tolist(), 'unseen_recall': values[512:].mean(0).tolist(),
                  'training_minus_native': (values[:512] - baseline[:512]).mean(0).tolist(),
                  'unseen_minus_native': (values[512:] - baseline[512:]).mean(0).tolist(),
                  'boundary_ties': ties, 'seconds': time.monotonic() - case_start,
                  'recall_sha256': sha(result_path), 'placement_replay': replay}
        records[name] = record
        witnesses[name] = metric_audit
        write(STUDY / 'scores' / f'{name}.json', record)
        write(STUDY / 'progress.json', {'status': 'scoring', 'completed_cases': list(records),
                                       'pid': os.getpid(), 'updated_utc': now()})
        del points, reference, query_positions, values, baseline
        gc.collect()
    guard(started)
    write(STUDY / 'summary.json', {'status': 'complete', 'completed_utc': now(),
          'contract_sha256': sha(STUDY / 'contract.json'), 'records': records,
          'truth_receipt_sha256': sha(TRAIN / 'truth-complete.json'), 'interpretation': plan['interpretation'],
          'limitations': plan['limitations'], 'no_parameter_selection': True, 'final_test_queries_used': False})
    write(STUDY / 'result-audit.json', {'status': 'passed', 'completed_utc': now(),
          'summary_sha256': sha(STUDY / 'summary.json'), 'contract_sha256': sha(STUDY / 'contract.json'),
          'source_truth_and_identity_hashes_checked': True, 'native_scores_both1024_replayed_exactly': True,
          'fractional_tie_fixture': fixture, 'metric_full_sort_witnesses': witnesses,
          'placement_replays': {name: row['placement_replay'] for name, row in records.items()},
          'final_test_queries_used': False})
    render(records)
    guard(started)
    stored = sum(p.stat().st_size for p in STUDY.rglob('*') if p.is_file())
    assert stored < .1 * 2**30
    write(STUDY / 'terminal.json', {'status': 'complete_and_audited', 'completed_utc': now(),
          'seconds': time.monotonic() - started, 'stored_bytes': stored,
          'peak_rss_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
          'summary_sha256': sha(STUDY / 'summary.json'), 'audit_sha256': sha(STUDY / 'result-audit.json'),
          'figures_sha256': {ext: sha(STUDY / f'anchor-unseen-recovery.{ext}') for ext in ['png', 'svg']},
          'GPU_used': False, 'new_fits': 0, 'final_test_queries_used': False})
    print(json.dumps(read(STUDY / 'terminal.json')))


if __name__ == '__main__':
    try:
        with threadpool_limits(limits=4):
            run()
    except Exception:
        failure = STUDY / 'failure.json'
        if STUDY.exists() and not failure.exists():
            write(failure, {'status': 'failed', 'utc': now(), 'traceback': traceback.format_exc()})
        raise
