"""Conditional, fixed-development insertion dose test with matched map controls."""
import gc
import itertools
import time
import numba
import numpy as np
from threadpoolctl import threadpool_limits
from hierarchy_common import H, checked, now, read, sha, write
from monet_followup_common import check, data, WINDOWS, PANELS
from monet_zoom_scores import bound_record, exhaustive, map_recall
from monet_pinned_core import align
from umap_frozen_transform import insert, wrapper_single, digest, VENDOR

OUT = H/'monet-insertion-dose-v1'
CASES = ['whole200k', 'full_unit', 'block_full_unit']
DOSES = [100, 400, 1600]
FAMILY = 204


def wait(folder):
    while not (folder/'terminal.json').exists(): check(); time.sleep(5)
    terminal = read(folder/'terminal.json'); assert terminal['status'] == 'complete'
    checked(folder/'summary.json', terminal['summary_sha256'])
    return read(folder/'summary.json')


def trigger(summary):
    return [r for r in summary['comparisons'] if r['effect'] == 'fitted_minus_reinserted'
            and r.get('case') == 'full_unit' and r['panel'] == 'inner_outer_core_training'
            and r['placement_loss_lead']]


def model(ctx, case):
    if case == 'whole200k':
        root = H/'monet-scale-fits200k-v1'/ctx['key']; receipt = bound_record(root)
        raw = np.load(root/'whole100-local.f32.npy'); a = receipt['cases']['whole100']['alignment']
        aligned = root/'whole100-aligned.f64.npy'; population = '200k'
        graph = H/'monet-scale-graphs200k-v1'/ctx['key']; bound_record(graph)
    else:
        root = ctx['fit']; raw = np.load(root/f'{case}-local.f32.npy')
        a = ctx['fr']['cases'][case]['alignment']; aligned = root/f'{case}-aligned.f64.npy'
        population = '1m'; graph = ctx['graph']
    transformed = align(raw, a); np.testing.assert_array_equal(transformed, np.load(aligned))
    np.testing.assert_array_equal(np.load(graph/'development-fullpos.u32.npy'), ctx['qids'])
    nn = np.load(graph/'development-nearest.i32.npy'); cos = np.load(graph/'development-cosine.f64.npy')
    return raw, a, (transformed-ctx['center'])*ctx['scale'], population, nn, cos, root, graph


def design():
    specs = []
    for d in [2, 3]:
        for panel in PANELS:
            def add(effect, coefficients, **rest):
                specs.append(dict(dimension=d, panel=panel, effect=effect, coefficients=coefficients, **rest))
            for case in CASES:
                for dose in DOSES[1:]:
                    add('dose_minus100', {f'{case}_e{dose}': 1, f'{case}_e100': -1}, case=case, dose=dose)
            for dose in DOSES:
                add('block_minus_whole', {f'block_full_unit_e{dose}': 1, f'full_unit_e{dose}': -1}, dose=dose)
                for case in ['full_unit', 'block_full_unit']:
                    add('one_million_minus200k', {f'{case}_e{dose}': 1, f'whole200k_e{dose}': -1}, case=case, dose=dose)
            for dose in DOSES[1:]:
                add('dose_by_block_interaction', {f'block_full_unit_e{dose}': 1, 'block_full_unit_e100': -1,
                                                f'full_unit_e{dose}': -1, 'full_unit_e100': 1}, dose=dose)
    assert len(specs)*3 == FAMILY
    return specs


def region(d, w):
    started = time.monotonic(); ctx = data(d, w); folder = OUT/ctx['key']; folder.mkdir()
    values = {p: {} for p in PANELS}; records = {}
    for case in CASES:
        raw, a, reference, population, nn, cos, fit, graph = model(ctx, case)
        original = digest(raw)
        for dose in DOSES:
            check(); key = f'{case}_e{dose}'; tick = time.monotonic(); cpu = time.process_time()
            placed, report = insert(raw, nn, cos, epochs=dose, check=check)
            insertion_seconds = time.monotonic()-tick; insertion_cpu = time.process_time()-cpu
            assert report['fixed_reference_unchanged'] and digest(raw) == original
            replay, _ = insert(raw, nn[[0, 127]], cos[[0, 127]], epochs=dose, check=check)
            np.testing.assert_array_equal(placed[[0, 127]], replay)
            public = wrapper_single(raw, nn[:1], cos[:1], epochs=dose)
            np.testing.assert_array_equal(public, placed[:1])
            query = (align(placed, a)-ctx['center'])*ctx['scale']
            if dose == 100: np.testing.assert_array_equal(query, np.load(ctx['old']/f'{case}-free-queries.npy'))
            np.save(folder/f'{key}-raw.f32.npy', placed); np.save(folder/f'{key}-query.f64.npy', query)
            errors = {}
            for panel in PANELS:
                q = query if panel == 'regional1m' else query[ctx['local']]
                truth = ctx['source'][panel][population]
                scores, _ = map_recall(reference, q, *truth, 15, [15, 250, 2000])
                direct = exhaustive(reference, q, *truth)
                np.testing.assert_allclose(scores, direct, atol=1e-14, rtol=0)
                if panel == 'global': assert np.all(scores <= ctx['coverage'][population][:, None]+1e-14)
                if dose == 100: np.testing.assert_array_equal(scores, np.load(ctx['old']/f'{case}-free-{panel}-recall.f64.npy'))
                errors[panel] = float(abs(scores-direct).max()); values[panel][key] = scores
                np.save(folder/f'{panel}-{key}-recall.f64.npy', scores)
            records[key] = {'epochs': dose, 'negative_sample_rate': 60, 'seed': 42,
                            'fixed_reference_sha256': original, 'fixed_reference_unchanged': True,
                            'source_population': population, 'source_rows': len(raw),
                            'insertion_wall_seconds': insertion_seconds, 'insertion_cpu_seconds': insertion_cpu,
                            'batch_partition_bitexact': True, 'first_query_public_wrapper_bitexact': True,
                            'original100_coordinate_and_scores_bitexact': dose == 100,
                            'exhaustive_tree_score_errors': errors, 'fit_receipt_sha256': sha(fit/'complete.json'),
                            'graph_receipt_sha256': sha(graph/'complete.json')}
            write(folder/'progress.json', {'status': 'dose_placement_and_fixed_query_scores', 'utc': now(), 'completed_case': key})
        del raw, reference; gc.collect()
    write(folder/'complete.json', {'status': 'complete', 'utc': now(), 'dimension': d, 'window': w,
          'seconds': time.monotonic()-started, 'cases': records, 'query_rows': len(ctx['qids']),
          'oldscore_receipt_sha256': sha(ctx['old']/'complete.json'),
          'files': {p.name: sha(p) for p in folder.glob('*.npy')}, 'confirmation_opened': False})
    return values


def analyze(values):
    specs = design(); regional = []; full = []
    source = np.load(H/'monet-identity-metadata-v1/source.u8.npy', mmap_mode='r')
    names = read(H/'monet-identity-metadata-v1/summary.json')['source_names']; labels = {}
    for d in [2, 3]:
        labels[d] = {}
        for panel in PANELS:
            chunks = []
            for w in WINDOWS:
                g = H/f'monet-scale-graphs1m-v1/{d}d-w{w:02d}'
                ids = np.load(g/'development-fullpos.u32.npy')
                if panel == 'global': ids = ids[np.load(H/f'monet-scale-scores1m-v1/{d}d-w{w:02d}/global-development-local.u32.npy')]
                chunks.append(source[ids])
            labels[d][panel] = np.concatenate(chunks)
    for spec in specs:
        parts = [sum(c*values[spec['dimension']][w][spec['panel']][case] for case, c in spec['coefficients'].items()) for w in WINDOWS]
        regional.append(np.stack([a.mean(0) for a in parts])); full.append(np.concatenate(parts))
    delta = np.concatenate(regional, axis=1); draws = np.array(list(itertools.product(range(4), repeat=4)), np.uint8)
    bootstrap = delta[draws].mean(1); ci = np.quantile(bootstrap, [.025/FAMILY, 1-.025/FAMILY], axis=0).T
    for name, a in [('regional-differences.f64.npy', delta), ('bootstrap-draws.u8.npy', draws), ('bootstrap-exact-regional.f64.npy', bootstrap)]: np.save(OUT/name, a)
    results = []
    for i, spec in enumerate(specs):
        label = labels[spec['dimension']][spec['panel']]; minimum = 8 if spec['panel'] == 'global' else 20
        cohorts = {names[int(s)]: {'n': int((label == s).sum()), 'difference': full[i][label == s].mean(0).tolist()}
                   for s in np.unique(label) if (label == s).sum() >= minimum}
        macro = np.mean([r['difference'] for r in cohorts.values()], axis=0) if cohorts else None
        mean = regional[i].mean(0); interval = ci[i*3:i*3+3]; positive = int((regional[i][:, 0] >= 0).sum())
        gain = mean[0] >= .01 and interval[0, 0] > 0
        keep = macro is not None and min(mean[1:]) >= -.01 and min(macro) >= -.02 and positive >= 3
        results.append({**spec, 'difference': mean.tolist(), 'family95_intervals': interval.tolist(),
                        'source_cohorts': cohorts, 'cohort_minimum_rows': minimum,
                        'source_macro_difference': None if macro is None else macro.tolist(), 'nonnegative_regions': positive,
                        'tight_gain_passed': bool(gain), 'retention_passed': bool(keep),
                        'followup_screen_passed': bool(gain and keep and spec['effect'] != 'dose_by_block_interaction')})
    means = {str(d): {panel: {case: np.concatenate([values[d][w][panel][case] for w in WINDOWS]).mean(0).tolist()
                            for case in values[d][WINDOWS[0]][panel]} for panel in PANELS} for d in [2, 3]}
    return dict(family_size=FAMILY, comparisons=results, means=means)


def run():
    queued = time.monotonic(); plan = read(H/'monet-insertion-dose-intent-v1.json'); write(OUT/'contract.json', plan)
    for path, digest in plan['input_sha256'].items(): check(); checked(path, digest)
    for name, digest in read(VENDOR/'manifest.json').items(): checked(VENDOR/name, digest)
    mechanism = wait(H/'monet-fit-insertion-diagnostic-v1'); audit = wait(H/'monet-fit-insertion-audit-v1')
    assert audit['all108metrics_and256regional_draws_reproduced']
    leads = trigger(mechanism)
    for lead in leads:
        assert any(all(lead[k] == v for k, v in row.items()) for row in audit['placement_loss_leads'])
    admission = {'utc': now(), 'triggered': bool(leads), 'qualifying_leads': leads,
                 'mechanism_summary_sha256': sha(H/'monet-fit-insertion-diagnostic-v1/summary.json'),
                 'mechanism_audit_sha256': sha(H/'monet-fit-insertion-audit-v1/summary.json')}
    write(OUT/'admission.json', admission)
    if not leads:
        write(OUT/'summary.json', {'status': 'complete', 'utc': now(), 'experiment_executed': False,
              'reason': 'Prespecified full_unit/core-panel placement-loss trigger did not pass in either dimension.',
              'admission_sha256': sha(OUT/'admission.json'), 'confirmation_opened': False, 'production_promotion': False})
        return
    active = time.monotonic(); values = {2: {}, 3: {}}
    for d in [2, 3]:
        for w in WINDOWS:
            values[d][w] = region(d, w)
            write(OUT/'progress.json', {'status': 'conditional_insertion_dose', 'utc': now(),
                  'completed_regions': sum(len(v) for v in values.values()), 'total_regions': 8})
    result = analyze(values)
    write(OUT/'summary.json', {'status': 'complete', 'utc': now(), 'experiment_executed': True,
          'seconds_including_queue': time.monotonic()-queued, 'active_seconds': time.monotonic()-active,
          'admission_sha256': sha(OUT/'admission.json'), **result,
          'confirmation_opened': False, 'production_promotion': False,
          'scope': 'Three frozen maps, three fixed insertion doses, eight fixed regions and the same1024 family-unseen development queries/128 global probes. Free regional views, not one global map. Every100-update coordinate and score replays the prior audited result. Full204-metric family; four regions per dimension, descriptive pilot only. No newfits, graph search, winner selection or protected confirmation.'})


if __name__ == '__main__':
    numba.set_num_threads(1)
    with threadpool_limits(limits=2): run()
