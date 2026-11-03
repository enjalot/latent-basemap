"""Measure actual stitched anchors and saved unseen placement on common identities."""
import gc
import sys
import numpy as np
from threadpoolctl import threadpool_limits
from window_diagnostic_common import *
sys.path.insert(0, str(C / 'priority-code-v1'))
sys.path.insert(0, str(C / 'training-generalization-code-v1'))
from score_validation import map_recall
from training_generalization_checks import map_witnesses, qualifications


def render(records):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True, sharey=True)
    labels = {'native': 'Direct native300K', 'refined': '2M short t-SNE + affine', 'window': 'Window stitch + affine'}
    colors = {'native': '#666666', 'refined': '#137a8b', 'window': '#c56b24'}
    for d in [2, 3]:
        for col, group in enumerate(['training', 'unseen']):
            ax = axes[d - 2, col]
            for kind in labels:
                ax.plot(BUDGETS, np.asarray(records[f'{kind}-{d}d'][group + '_recall']) * 100,
                        'o-', color=colors[kind], label=labels[kind], markersize=4)
            ax.set(xscale='log', ylim=(0, 100), title=f'{d}D · {group} queries (512)',
                   xlabel='Map candidates inspected', ylabel='Source top-15 recovered (%)')
            ax.set_xticks([15, 250, 2000, 16000], ['15', '250', '2,000', '16,000'])
            ax.grid(alpha=.2)
            ax.legend(fontsize=8, loc='upper left')
    fig.suptitle('Existing layouts on the same 1,999,488 training references')
    fig.text(.5, .02, 'Training queries participated in fitting; query groups differ. Descriptive, not independent test evidence.', ha='center', fontsize=9)
    fig.tight_layout(rect=(0, .05, 1, .96))
    for ext in ['png', 'svg']:
        fig.savefig(STUDY / f'anchor-unseen-recovery.{ext}', dpi=160)
    plt.close(fig)


def run():
    started = time.monotonic()
    plan = qualify()
    assert not (STUDY / 'scores').exists()
    (STUDY / 'scores').mkdir()
    fixture = qualifications()
    selected = np.load(TRAIN / 'training_query_indices.u32.npy')
    dev = np.load(TRAIN / 'development_query_indices.u32.npy')
    ids = np.load(GRAPH / 'store_rows.u32.npy')
    mask = np.ones(len(ids), bool)
    mask[selected] = False
    refs = np.load(TRAIN / 'reference_store_rows.u32.npy')
    qids = np.load(TRAIN / 'query_store_rows.u32.npy')
    assert len(ids) == 2000000 and len(selected) == len(dev) == 512
    assert mask.sum() == 1999488 and np.all(ids >= 260000)
    assert len(np.unique(ids)) == len(ids)
    np.testing.assert_array_equal(ids[mask], refs)
    np.testing.assert_array_equal(ids[selected], qids[:512])
    np.testing.assert_array_equal(250000 + dev, qids[512:])
    np.testing.assert_array_equal(np.load(C / 'density-2m-v1/query_store_rows.u32.npy')[dev], qids[512:])
    assert np.intersect1d(refs, qids).size == 0 and qids[512:].max() < 255000
    offsets = np.load(TRAIN / 'offsets.u64.npy')
    truth = np.load(TRAIN / 'truth_indices.u32.npy')
    mass = np.load(TRAIN / 'truth_mass.f64.npy')
    assert len(offsets) == 1025 and offsets[-1] == len(truth) == len(mass)
    assert truth.max() < len(refs)
    for a, b in zip(offsets[:-1], offsets[1:]):
        np.testing.assert_allclose(mass[int(a):int(b)].sum(), 15, atol=1e-12, rtol=0)
    nearest = np.load(SEARCH / 'nearest.u32.npy', mmap_mode='r')[2000000 + dev]
    similarity = np.load(SEARCH / 'cosine.f32.npy', mmap_mode='r')[2000000 + dev]
    cap = module('window_diagnostic_cap', C / 'affine-totalcap-3d200-code-v1/totalcap.py')
    old = read(PRIOR / 'summary.json')['records']
    records, witnesses = {}, {}
    for d in [2, 3]:
        guard()
        for kind in ['native', 'refined']:
            name = f'{kind}-{d}d'
            values = np.load(PRIOR / f'scores/{name}-recall.f64.npy')
            assert values.shape == (1024, len(BUDGETS))
            for group, section in [('training', values[:512]), ('unseen', values[512:])]:
                np.testing.assert_array_equal(section.mean(0), old[name][group + '_recall'])
            records[name] = old[name]
        points = np.load(WINDOW / f'fits/{d}d/stitched.f64.npy')
        native = np.load(TRAIN / f'native-{d}d-training.f32.npy').astype(np.float64)
        assert points.dtype == np.float64 and points.shape == native.shape == (2000000, d)
        assert np.isfinite(points).all()
        motion = points - native
        direct = np.array(np.load(C / f'density-300k-v1/maps/2m-constant-{d}d-300000/coordinates.f32.npy', mmap_mode='r')[2000000 + dev])
        affine = module(f'window_diagnostic_affine_{d}', C / ('affine-bounded-code-v1' if d == 2 else 'affine-bounded-3d200-code-v1') / 'affine_displacement.py')
        proposed, _ = affine.affine_displacement(direct, native, motion, nearest, similarity, .1)
        proposed, _ = cap.totalcap(direct, proposed)
        unseen = np.array(np.load(WINDOW / f'maps/{d}d/affine/coordinates.f32.npy', mmap_mode='r')[2000000 + dev])
        np.testing.assert_array_equal(proposed, unseen)
        scalar = cap.scalar_cap(direct, affine.scalar_lstsq(direct, native, motion, nearest, similarity, .1))
        np.testing.assert_allclose(scalar, unseen, atol=2e-6, rtol=1e-7)
        query = np.concatenate([points[selected], unseen])
        reference = points[mask]
        values, ties = map_recall(reference, query, offsets, truth, mass, 15, BUDGETS)
        guard()
        witnesses[str(d)] = {'map_full_sort': map_witnesses(reference, query, offsets, truth, mass, values, BUDGETS),
            'all512_unseen_placements_bit_exact': True,
            'all512_independent_scalar_placements_max_error': float(np.max(abs(scalar - unseen)))}
        name = f'window-{d}d'
        output = STUDY / f'scores/{name}-recall.f64.npy'
        np.save(output, values)
        baseline = np.load(PRIOR / f'scores/refined-{d}d-recall.f64.npy')
        records[name] = {'dimension': d, 'kind': 'window', 'budgets': BUDGETS,
            'training_recall': values[:512].mean(0).tolist(), 'unseen_recall': values[512:].mean(0).tolist(),
            'training_minus_short_tsne': (values[:512] - baseline[:512]).mean(0).tolist(),
            'unseen_minus_short_tsne': (values[512:] - baseline[512:]).mean(0).tolist(),
            'boundary_ties': ties, 'recall_sha256': sha(output)}
        write(STUDY / f'scores/{name}.json', records[name])
        del points, native, motion, reference, query, values, baseline
        gc.collect()
    guard()
    write(STUDY / 'summary.json', {'status': 'complete', 'completed_utc': now(),
        'contract_sha256': sha(STUDY / 'contract.json'), 'records': records,
        'interpretation': plan['interpretation'], 'limitations': plan['limitations'],
        'seconds': time.monotonic() - started, 'final_test_queries_used': False})
    write(STUDY / 'result-audit.json', {'status': 'passed', 'completed_utc': now(),
        'summary_sha256': sha(STUDY / 'summary.json'), 'all_input_hashes_checked': True,
        'reference_and_query_roles_replayed': True, 'inherited_control_means_replayed_exactly': True,
        'fractional_tie_fixture': fixture, 'witnesses': witnesses, 'final_test_queries_used': False})
    render(records)


if __name__ == '__main__':
    with threadpool_limits(limits=4):
        run()
