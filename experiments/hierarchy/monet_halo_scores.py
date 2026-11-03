"""Mechanism-only heldout evaluation of equal-update source-graph halos."""
import os
import time
import numba
import numpy as np
from threadpoolctl import threadpool_limits
from hierarchy_common import H, read, write, now, sha, checked, guard
from monet_pinned_core import align
from monet_zoom_scores import bound_record, exhaustive, map_recall, totalcap, scalar_cap
from monet_scale_scores import remap_truth
from umap_frozen_transform import insert, VENDOR

OUT = H/'monet-halo-scores-v2'
FIT = H/'monet-halo-fits-v1'
BASE = H/'monet-scale-scores1m-v1'
GRAPH = H/'monet-scale-graphs1m-v1'
GLOBAL = H/'monet-global-coverage-v1'
CASES = ['geometry', 'sourcegraph', 'fullcontext16']
CONTROLS = ['full200', 'full_unit', 'block_full_unit']


def check(): guard(float(os.environ['HIERARCHY_STUDY_DEADLINE']))


def cohort_summary(difference, labels, names, minimum):
    counts = {names[int(s)]: int((labels == s).sum()) for s in np.unique(labels)}
    cohorts = {names[int(s)]: {'n': int((labels == s).sum()),
                'difference': difference[labels == s].mean(0).tolist()}
               for s in np.unique(labels) if (labels == s).sum() >= minimum}
    macro = np.mean([r['difference'] for r in cohorts.values()], axis=0) if cohorts else None
    return cohorts, macro, counts


def region(d):
    key = f'{d}d-w00'; start = time.monotonic()
    while not (BASE/key/'complete.json').exists():
        check()
        if (BASE/'terminal.json').exists(): assert read(BASE/'terminal.json')['status'] == 'complete'
        time.sleep(5)
    old = BASE/key; previous = bound_record(old); graph = GRAPH/key; gr = bound_record(graph)
    folder = OUT/key; folder.mkdir()
    ids = np.load(graph/'reference-fullpos.u32.npy'); qids = np.load(graph/'development-fullpos.u32.npy')
    center = np.asarray(previous['common_canonical_center']); scale = previous['common_canonical_scale']
    base = np.load(old/'native1m-capped-queries.npy')
    nn = np.load(graph/'development-nearest.i32.npy'); cos = np.load(graph/'development-cosine.f64.npy')
    regional = [np.load(graph/f'truth-{name}.npy') for name in ['indptr.u32', 'indices.u32', 'weights.f64']]
    specs = read(GLOBAL/'query-roles.json')
    selected = np.array([i for i, item in enumerate(specs) if item['dimension'] == d and item['window'] == 0])
    local = np.array([specs[i]['development_local_row'] for i in selected]); assert len(local) == 16
    np.testing.assert_array_equal(local, np.load(old/'global-development-local.u32.npy'))
    np.testing.assert_array_equal(qids[local], np.load(GLOBAL/'query-fullpos.u32.npy')[selected])
    global_truth, coverage = remap_truth(ids, np.load(GLOBAL/'truth-indices.u32.npy'), np.load(GLOBAL/'truth-weights.f64.npy'),
                                       np.load(GLOBAL/'truth-indptr.u32.npy'), selected)
    np.testing.assert_array_equal(coverage, np.load(old/'1m-global-source-coverage.f64.npy'))
    owner = np.load(H/f'monet-graph-halos-v1/{key}/core-owner.i8.npy')
    scores = {mode: {panel: {} for panel in ['regional1m', 'global']} for mode in ['capped', 'free']}
    for mode in scores:
        for panel in scores[mode]:
            for case in CONTROLS:
                scores[mode][panel][case] = np.load(old/f'{case}-{mode}-{panel}-recall.f64.npy')
    records = {}
    for case in CASES:
        check(); fit = FIT/key/case; fr = bound_record(fit); raw = np.load(fit/'local.f32.npy')
        assert fr['total_row_epochs_with_parent'] == 200*len(ids)
        rebuilt = np.empty_like(raw)
        for j in range(16): rebuilt[owner == j] = np.load(fit/f'core{j:02d}.f32.npy')
        np.testing.assert_array_equal(rebuilt, raw)
        aligned = align(raw, fr['alignment']); np.testing.assert_array_equal(aligned, np.load(fit/'aligned.f64.npy'))
        placed, report = insert(raw, nn, cos, mode='standard', check=check)
        replay, _ = insert(raw, nn[[0, 127]], cos[[0, 127]], mode='standard', check=check)
        np.testing.assert_array_equal(replay, placed[[0, 127]]); assert report['fixed_reference_unchanged']
        proposed = (align(placed, fr['alignment'])-center)*scale
        capped, active = totalcap(base, proposed.astype(np.float32))
        np.testing.assert_allclose(scalar_cap(base, proposed.astype(np.float32)), capped, atol=2e-6, rtol=1e-7)
        assert np.linalg.norm(capped.astype(np.float64)-base, axis=1).max() <= 5
        reference = (aligned-center)*scale
        records[case] = {'fit_receipt_sha256': sha(fit/'complete.json'), 'fixed_reference_unchanged': True,
                         'cap_clipped': int(active.sum()), 'witness_max_error': {}}
        for mode, query in [('capped', capped), ('free', proposed)]:
            np.save(folder/f'{case}-{mode}-queries.npy', query)
            for panel, truth, selected_query in [('regional1m', regional, query), ('global', global_truth, query[local])]:
                result, _ = map_recall(reference, selected_query, *truth, 15, [15, 250, 2000])
                direct = exhaustive(reference, selected_query, *truth)
                np.testing.assert_allclose(direct, result, atol=1e-14, rtol=0)
                if panel == 'global': assert np.all(result <= coverage[:, None]+1e-14)
                records[case]['witness_max_error'][f'{mode}-{panel}'] = float(abs(direct-result).max())
                scores[mode][panel][case] = result; np.save(folder/f'{case}-{mode}-{panel}-recall.f64.npy', result)
    old_partial = H/'monet-halo-scores-v1'/key
    replayed = {}
    if old_partial.exists():
        for previous_file in sorted(old_partial.glob('*.npy')):
            current = folder/previous_file.name
            assert current.exists() and sha(current) == sha(previous_file)
            replayed[previous_file.name] = sha(previous_file)
    labels = np.load(H/'monet-identity-metadata-v1/source.u8.npy', mmap_mode='r')[qids]
    names = read(H/'monet-identity-metadata-v1/summary.json')['source_names']; comparisons = []
    for mode in scores:
        for panel in scores[mode]:
            source = labels if panel == 'regional1m' else labels[local]; minimum = 20 if panel == 'regional1m' else 8
            for control in ['geometry', 'fullcontext16', 'full_unit', 'block_full_unit']:
                diff = scores[mode][panel]['sourcegraph']-scores[mode][panel][control]; mean = diff.mean(0)
                cohorts, macro, counts = cohort_summary(diff, source, names, minimum)
                tight = bool(mean[0] >= .01)
                broad = bool(min(mean[1:]) >= -.01)
                cohort_pass = bool(min(macro) >= -.02) if macro is not None else None
                comparisons.append({'dimension': d, 'mode': mode, 'panel': panel, 'candidate': 'sourcegraph', 'control': control,
                      'difference': mean.tolist(), 'source_cohorts': cohorts,
                      'source_macro_difference': macro.tolist() if macro is not None else None,
                      'cohort_minimum_rows': minimum, 'cohort_retention_evaluable': bool(cohorts),
                      'all_source_cohort_counts': counts,
                      'tight_gain_passed': tight, 'broad_retention_passed': broad,
                      'cohort_retention_passed': cohort_pass,
                      'descriptive_gain_retention': bool(tight and broad and cohort_pass is True),
                      'missing_cohort_policy': 'Original minimum unchanged. No eligible source cohort means unassessable and cannot admit followup.',
                      'confidence_interval': None, 'reason_no_interval': 'One fixed parent region; not an independent regional replication.'})
    admitted = []
    for mode in scores:
        selected = [r for r in comparisons if r['mode'] == mode and r['control'] in ['geometry', 'full_unit']]
        assert len(selected) == 4
        if all(r['descriptive_gain_retention'] for r in selected): admitted.append(mode)
    result = {'status': 'complete', 'utc': now(), 'seconds': time.monotonic()-start, 'dimension': d, 'window': 0,
              'means': {mode: {panel: {case: a.mean(0).tolist() for case, a in cases.items()} for panel, cases in panels.items()} for mode, panels in scores.items()},
              'comparisons': comparisons, 'development_only_followup_modes': admitted, 'measurements': records,
              'replayed_failed_attempt_files_bitexact': replayed,
              'oldscale_receipt_sha256': sha(old/'complete.json'), 'graph_receipt_sha256': sha(graph/'complete.json'),
              'files': {p.name: sha(p) for p in folder.glob('*.npy')}, 'confirmation_quality_opened': False}
    write(folder/'complete.json', result); return result


def run():
    start = time.monotonic(); plan = read(H/'monet-halo-score-intent-v2.json'); write(OUT/'contract.json', plan)
    while not (H/'monet-halo-scores-v1/terminal.json').exists(): check(); time.sleep(5)
    # Release the two fitting CPUs before this two-CPU evaluation.
    while not (FIT/'terminal.json').exists(): check(); time.sleep(5)
    assert read(FIT/'terminal.json')['status'] == 'complete'
    for path, digest in plan['input_sha256'].items(): checked(path, digest)
    for name, digest in read(VENDOR/'manifest.json').items(): checked(VENDOR/name, digest)
    regions = [region(d) for d in [2, 3]]
    write(OUT/'summary.json', {'status': 'complete', 'utc': now(), 'seconds': time.monotonic()-start,
          'regions': regions, 'comparison_metrics': 96, 'confirmation_quality_opened': False, 'production_promotion': False,
          'scope': 'One fixed1M parent per dimension,128 old regional development queries and16 fixed full-source probes each. Equal200N updated-row budget; same global1M query insertion for every assembled map, with capped/free modes. Isolates fitting context, not local-routing quality. All96 metric contrasts descriptive; no regional population confidence interval. Replication and later confirmation required.'})


if __name__ == '__main__':
    numba.set_num_threads(1)
    with threadpool_limits(limits=2): run()
