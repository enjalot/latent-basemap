"""Build and audit both fixed refined-mode maps and all 54 paired contrasts."""
import gc
import traceback
from threadpoolctl import threadpool_limits
from mode_common import *
from scipy.spatial import cKDTree
from campaign_native_local_cap import score, BUDGETS
from campaign_density_score import truth_arrays
from local_cap_geometry import paired_bootstrap
from audit_native_init_result import verify_metrics, explicit_bootstrap


def macro(left, right):
    return min(float(np.min(np.asarray(left[p][kind][field]) - right[p][kind][field]))
        for p in BUDGETS for kind in ['cohort_macro', 'continuity_cohort_macro']
        for field in ['field', 'decade', 'type'])


def render(means, comparisons):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharey=True)
    columns = {'original250k': [0, 1, 2], 'density2m': [4, 5, 6, 7]}
    for di, dimension in enumerate([2, 3]):
        for pi, panel in enumerate(BUDGETS):
            ax = axes[di, pi]
            for case, label, color in [('direct', 'Native 300K', '#666666'),
                    ('incumbent', 'Retained bounded affine', '#137a8b'),
                    ('uncapped', 'Refined mode (uncapped control)', '#bb9c6c'),
                    ('cap5', 'Refined mode + cap5', '#c45031')]:
                vals = np.asarray(means[str(dimension)][case])[columns[panel]] * 100
                ax.plot(BUDGETS[panel], vals, 'o-', label=label, color=color)
            ax.set(xscale='log', ylim=(0, 100), xlabel='Map neighbors inspected',
                   ylabel='Source top-15 recovered (%)', title=f'{dimension}D · {panel}')
            ax.set_xticks(BUDGETS[panel], [f'{b:,}' for b in BUDGETS[panel]])
            ax.grid(alpha=.2)
            ax.legend(fontsize=8, loc='upper left')
    fig.suptitle('Mode placement onto the fixed short-refinement anchors')
    fig.text(.5, .018, 'Same 5K reused development queries; 2D50 / 3D200 anchors. Cap5 tested against native and retained affine maps.',
             ha='center', fontsize=9)
    fig.tight_layout(rect=(0, .045, 1, .96))
    for ext in ['png', 'svg']:
        fig.savefig(STUDY / f'recovery.{ext}', dpi=160)
    plt.close(fig)


def run():
    started = time.monotonic()
    check = lambda: guard(started)
    plan = qualify(started)
    if any((STUDY / name).exists() for name in ['maps', 'summary.json', 'result-audit.json']):
        raise FileExistsError('Preserve previous mode attempt')
    assert read(STUDY / 'math-qualification.json')['status'] == 'passed'
    metadata = read(ROOT / 'validation/query-metadata.json')
    np.testing.assert_array_equal([r['store_row'] for r in metadata], np.arange(250000, 255000))
    np.testing.assert_array_equal([r['row'] for r in metadata], np.load(C / 'density-2m-v1/query_source_rows.u32.npy'))
    truths = {'original250k': truth_arrays(ROOT / 'validation/source-truth'),
              'density2m': truth_arrays(C / 'density-2m-v1/source-truth', nested=True)}
    nearest = np.load(SEARCH / 'nearest.u32.npy', mmap_mode='r')
    similarity = np.load(SEARCH / 'cosine.f32.npy', mmap_mode='r')
    assert nearest.shape == similarity.shape == (2005000, 30)
    anchors = np.load(ROOT / 'training/uniform-2000000/graph/store_rows.u32.npy')
    for role in ['reference', 'query']:
        assert np.intersect1d(anchors, np.load(C / f'density-2m-v1/{role}_store_rows.u32.npy')).size == 0
    assert np.all(anchors >= 260000)
    values, records, geometry_audits, metric_witnesses = {}, {}, {}, {}
    for dimension in [2, 3]:
        check()
        p = paths(dimension)
        base = np.load(p['direct'])
        assert base.shape == (2005000, dimension) and base.dtype == np.float32
        points = geometry(dimension)
        spacing = cKDTree(points).query(points, k=2, workers=4)[0][:, 1]
        h = 2 * float(np.median(spacing))
        assert np.isfinite(h) and h > 0
        for i in [0, 1, 271, 999999, 1999999]:
            distances = np.linalg.norm(points - points[i], axis=1)
            distances[i] = np.inf
            np.testing.assert_allclose(spacing[i], distances.min(), atol=1e-12, rtol=1e-12)
        del spacing, distances
        mapping_started = time.monotonic()
        maps = {}
        for case in ['uncapped', 'cap5']:
            folder = STUDY / f'maps/{dimension}d/{case}'
            folder.mkdir(parents=True, exist_ok=False)
            maps[case] = np.lib.format.open_memmap(folder / 'coordinates.f32.npy', mode='w+', dtype=np.float32, shape=base.shape)
        clipped, max_length = 0, 0.
        for begin in range(0, len(base), 512):
            check()
            end = min(begin + 512, len(base))
            raw = mode_place(similarity[begin:end], nearest[begin:end], points, h)
            capped, active = totalcap(base[begin:end], raw)
            maps['uncapped'][begin:end], maps['cap5'][begin:end] = raw, capped
            clipped += int(active.sum())
            max_length = max(max_length, float(np.max(np.linalg.norm(capped.astype(np.float64) - base[begin:end], axis=1))))
            if begin % 65536 == 0:
                write_json(STUDY / 'progress.json', {'status': 'mapping', 'dimension': dimension,
                    'rows': end, 'pid': os.getpid(), 'updated_utc': now()})
        mapping_seconds = time.monotonic() - mapping_started
        for case, coordinates in maps.items():
            coordinates.flush()
            folder = STUDY / f'maps/{dimension}d/{case}'
            write_json(folder / 'complete.json', {'status': 'complete', 'dimension': dimension, 'case': case,
                'contract_sha256': sha256(STUDY / 'contract.json'), 'bandwidth': h,
                'coordinate_sha256': sha256(folder / 'coordinates.f32.npy'),
                'parent_snapshot_receipt_sha256': sha256(p['snapshot'] / 'complete.json'),
                'clipped_rows': clipped if case == 'cap5' else 0,
                'maximum_total_displacement': max_length if case == 'cap5' else None,
                'mapping_seconds_both_rules': mapping_seconds, 'final_test_queries_used': False})
        # Check stored composition and every movement bound independently of the build loop.
        largest = np.linalg.norm(maps['uncapped'].astype(np.float64) - base, axis=1)
        witness_ids = np.unique(np.r_[[0, 271, 249999, 250000, 1999999, 2000000, 2000271, 2004999], np.argsort(largest)[-20:]])
        oracle = scalar_mode(similarity[witness_ids], nearest[witness_ids], points, h)
        np.testing.assert_allclose(oracle, maps['uncapped'][witness_ids], atol=2e-6, rtol=1e-7)
        cap_oracle = scalar_cap(base[witness_ids], oracle)
        np.testing.assert_allclose(cap_oracle, maps['cap5'][witness_ids], atol=2e-6, rtol=1e-7)
        for begin in range(0, len(base), 8192):
            check()
            end = min(begin + 8192, len(base))
            expected, active = totalcap(base[begin:end], maps['uncapped'][begin:end])
            np.testing.assert_array_equal(expected.view(np.uint32), maps['cap5'][begin:end].view(np.uint32))
            np.testing.assert_array_equal(maps['uncapped'][begin:end][~active], maps['cap5'][begin:end][~active])
            assert np.all(np.linalg.norm(maps['cap5'][begin:end].astype(np.float64) - base[begin:end], axis=1) <= 5)
        geometry_audits[str(dimension)] = {'all_rows_cap_composition_and_movement_bound_passed': True,
            'unclipped_rows_bit_identical': True, 'scalar_witness_indices': witness_ids.tolist(),
            'scalar_mode_maximum_error': float(np.max(np.abs(oracle - maps['uncapped'][witness_ids]))),
            'scalar_capped_maximum_error': float(np.max(np.abs(cap_oracle - maps['cap5'][witness_ids]))),
            'bandwidth': h, 'clipped_rows': clipped, 'maximum_movement': max_length,
            'spacing_full_distance_witnesses': [0, 1, 271, 999999, 1999999]}
        values[dimension], records[dimension], metric_witnesses[str(dimension)] = {}, {}, {}
        for control, folder, coordinates in [('direct', p['direct_scores'], base),
                                             ('incumbent', p['incumbent_scores'], np.load(p['incumbent']))]:
            values[dimension][control], records[dimension][control], metric_witnesses[str(dimension)][control] = verify_metrics(folder, coordinates, metadata, truths, check)
        for case in ['uncapped', 'cap5']:
            folder = STUDY / f'scores/{dimension}d/{case}'
            folder.mkdir(parents=True, exist_ok=False)
            map_path = STUDY / f'maps/{dimension}d/{case}/coordinates.f32.npy'
            binding = {'coordinate_sha256': sha256(map_path), 'contract_sha256': sha256(STUDY / 'contract.json')}
            values[dimension][case], records[dimension][case] = score(maps[case], folder, binding, metadata, truths, check)
            audited, audited_record, witness = verify_metrics(folder, maps[case], metadata, truths, check)
            np.testing.assert_array_equal(audited, values[dimension][case])
            records[dimension][case] = audited_record
            metric_witnesses[str(dimension)][case] = witness
            write_json(folder / 'complete.json', {'status': 'complete', **binding,
                'score_sha256': {panel: sha256(folder / panel / 'score.json') for panel in BUDGETS}, 'final_test_queries_used': False})
        del points, base, maps, largest
        gc.collect()
    delta = np.concatenate([values[d]['cap5'] - values[d][c] for d in [2, 3] for c in CONTROLS], axis=1)
    assert delta.shape == (5000, 54)
    boot = paired_bootstrap(delta, plan['bootstrap_resamples'], plan['bootstrap_seed'], check)
    ci = np.quantile(boot, [.025 / 54, 1 - .025 / 54], axis=0).T
    comparisons = []
    for di, dimension in enumerate([2, 3]):
        result = {'dimension': dimension, 'controls': {}}
        for j, control in enumerate(CONTROLS):
            offset = di * 27 + j * 9
            mean = delta[:, offset:offset + 9].mean(0)
            interval = ci[offset:offset + 9]
            worst = macro(records[dimension]['cap5'], records[dimension][control])
            keep = min(mean[[1, 2, 3, 5, 6, 7, 8]]) >= -.005 and worst >= -.01
            gain = min(mean[[0, 4]]) >= (.01 if control == 'direct' else .005) and min(interval[[0, 4], 0]) > 0
            result['controls'][control] = {'difference': mean.tolist(), 'family95_intervals': interval.tolist(),
                'minimum_cohort_macro_difference': worst, 'decision_relevant': control != 'uncapped',
                'retention_passed': bool(keep) if control != 'uncapped' else None,
                'screen_passed': bool(keep and gain) if control != 'uncapped' else None}
        result['passes_all_controls_and_geometry'] = all(result['controls'][c]['screen_passed'] for c in ['direct', 'incumbent']) and geometry_audits[str(dimension)]['maximum_movement'] <= 5
        comparisons.append(result)
    np.save(STUDY / 'paired-query-differences.f64.npy', delta)
    np.save(STUDY / 'bootstrap-differences.f64.npy', boot)
    means = {str(d): {case: v.mean(0).tolist() for case, v in values[d].items()} for d in [2, 3]}
    write_json(STUDY / 'summary.json', {'status': 'complete', 'completed_utc': now(),
        'contract_sha256': sha256(STUDY / 'contract.json'), 'metrics': METRICS, 'family_size': 54,
        'bootstrap_resamples': plan['bootstrap_resamples'], 'bootstrap_seed': plan['bootstrap_seed'],
        'means': means, 'comparisons': comparisons, 'geometry': geometry_audits,
        'paired_query_sha256': sha256(STUDY / 'paired-query-differences.f64.npy'),
        'bootstrap_sha256': sha256(STUDY / 'bootstrap-differences.f64.npy'),
        'seconds_before_bootstrap_audit': time.monotonic() - started,
        'no_automatic_extension_or_cap_bandwidth_sweep': True, 'final_test_queries_used': False})
    matrix = np.column_stack([-np.eye(3, dtype=np.int64), np.ones(3, dtype=np.int64)])
    independent = np.concatenate([np.einsum('ck,kqm->qcm', matrix,
        np.stack([values[d][c] for c in CONTROLS] + [values[d]['cap5']])).reshape(5000, 27) for d in [2, 3]], axis=1)
    np.testing.assert_array_equal(independent, delta)
    replay = explicit_bootstrap(independent, plan['bootstrap_resamples'], plan['bootstrap_seed'], check)
    np.testing.assert_allclose(replay, boot, atol=5e-14, rtol=0)
    replay_ci = np.quantile(replay, [.025 / 54, 1 - .025 / 54], axis=0).T
    np.testing.assert_allclose(replay_ci, ci, atol=5e-14, rtol=0)
    for di, dimension in enumerate([2, 3]):
        flags = []
        for j, control in enumerate(['direct', 'incumbent']):
            offset = di * 27 + j * 9
            mean = independent[:, offset:offset + 9].mean(0)
            interval = replay_ci[offset:offset + 9]
            worst = min(float(np.min(np.asarray(records[dimension]['cap5'][panel][kind][field]) - records[dimension][control][panel][kind][field]))
                        for panel in BUDGETS for kind in ['cohort_macro', 'continuity_cohort_macro'] for field in ['field', 'decade', 'type'])
            keep = all(mean[m] >= -.005 for m in [1, 2, 3, 5, 6, 7, 8]) and worst >= -.01
            gain = all(mean[m] >= (.01 if j == 0 else .005) and interval[m, 0] > 0 for m in [0, 4])
            row = comparisons[di]['controls'][control]
            np.testing.assert_allclose(worst, row['minimum_cohort_macro_difference'], atol=1e-14, rtol=0)
            assert row['retention_passed'] == bool(keep) and row['screen_passed'] == bool(keep and gain)
            flags.append(bool(keep and gain))
        assert comparisons[di]['passes_all_controls_and_geometry'] == (all(flags) and geometry_audits[str(dimension)]['maximum_movement'] <= 5)
    write_json(STUDY / 'result-audit.json', {'status': 'passed', 'completed_utc': now(),
        'summary_sha256': sha256(STUDY / 'summary.json'), 'geometry': geometry_audits,
        'metric_witnesses': metric_witnesses, 'all54_contrasts_and4_primary_control_screens_replayed': True,
        'bootstrap_max_absolute_difference': float(np.max(np.abs(replay - boot))),
        'final_test_queries_used': False})
    render(means, comparisons)
    check()
    stored = sum(p.stat().st_size for p in STUDY.rglob('*') if p.is_file())
    assert stored < .5 * 2**30
    write_json(STUDY / 'terminal.json', {'status': 'complete_and_audited', 'completed_utc': now(),
        'seconds': time.monotonic() - started, 'summary_sha256': sha256(STUDY / 'summary.json'),
        'audit_sha256': sha256(STUDY / 'result-audit.json'), 'stored_bytes': stored,
        'peak_rss_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
        'figures_sha256': {ext: sha256(STUDY / f'recovery.{ext}') for ext in ['png', 'svg']},
        'new_fits': 0, 'GPU_used': False, 'final_test_queries_used': False})
    print(json.dumps(read(STUDY / 'terminal.json')))


if __name__ == '__main__':
    try:
        with threadpool_limits(limits=4):
            run()
    except Exception:
        if STUDY.exists() and not (STUDY / 'failure.json').exists():
            write_json(STUDY / 'failure.json', {'status': 'failed', 'utc': now(), 'traceback': traceback.format_exc()})
        raise
