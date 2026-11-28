"""A fixed second continuation seed for the sole positive 1M block contrast."""
import itertools
import time
import numba
import numpy as np
from threadpoolctl import threadpool_limits
from hierarchy_common import H, read, write, now, sha
from monet_followup_common import check, admitted, data, WINDOWS, PANELS
from monet_pinned_core import fuzzy_graph, continue_layout, align
from monet_full_context_core import continue_core
from monet_zoom_scores import map_recall, exhaustive
from umap_frozen_transform import insert

OUT = H/'monet-continuation-seed-v2'
CASES = ['full_unit', 'block_full_unit']


def region(w):
    started = time.monotonic(); ctx = data(2, w); folder = OUT/ctx['key']; folder.mkdir()
    fr = ctx['fr']; graphroot = ctx['graph']; old = ctx['old']; fit = ctx['fit']
    parent = np.load(fit/'parent100-local.f32.npy'); owner = np.load(fit/'complete-owner.i8.npy'); n = len(parent)
    assert n == 1000000 and set(np.unique(owner)) == set(range(4))
    cores = [np.flatnonzero(owner == j).astype(np.int32) for j in range(4)]
    np.testing.assert_array_equal(np.sort(np.concatenate(cores)), np.arange(n))
    seed = 2026101980+1000*w
    assert seed != fr['cases']['full_unit']['seed']
    transform = fr['cases']['parent100']['alignment']
    graph, _, _ = fuzzy_graph(np.load(graphroot/'neighbors-with-self.i32.npy'), np.load(graphroot/'cosdist-with-self.f32.npy'), fr['fit_seed'])
    numba.set_num_threads(4)
    np.save(folder/'parent100-local.f32.npy', parent); np.save(folder/'complete-owner.i8.npy', owner)
    before = parent.copy()
    whole, record = continue_layout(parent, graph, 100, seed, None, check, negative_range=n, negative_scale=1., adaptation_samples=0)
    np.testing.assert_array_equal(parent, before)
    np.save(folder/'full_unit-local.f32.npy', whole); np.save(folder/'full_unit-aligned.f64.npy', align(whole, transform))
    records = {'full_unit': {'seed': seed, 'continuation': record, 'total_row_epochs': 200*n}}
    write(folder/'progress.json', {'status': 'whole_continuation_complete', 'utc': now(), 'window': w})
    blocked = parent.copy(); parts = []
    for j, core in enumerate(cores):
        check(); points, rec = continue_core(parent, graph, core, 100, seed+10000*j, check, negative_range=n, negative_scale=1., adaptation_samples=0)
        np.testing.assert_array_equal(parent, before)
        np.save(folder/f'block_full_unit-core{j}.f32.npy', points); blocked[core] = points
        rec.update(child=j, seed=seed+10000*j); parts.append(rec)
        write(folder/'progress.json', {'status': 'block_continuation', 'utc': now(), 'window': w, 'completed_cores': j+1})
    assert sum(p['core_row_epochs'] for p in parts) == 100*n
    assert sum(p['directed_core_edges'] for p in parts) == parts[0]['parent_directed_edges']
    records['block_full_unit'] = {'cores': parts, 'total_row_epochs': 200*n}
    np.save(folder/'block_full_unit-local.f32.npy', blocked); np.save(folder/'block_full_unit-aligned.f64.npy', align(blocked, transform))
    del graph, whole, blocked, before
    numba.set_num_threads(1)
    nn = np.load(graphroot/'development-nearest.i32.npy'); cos = np.load(graphroot/'development-cosine.f64.npy')
    scores = {panel: {} for panel in PANELS}
    for case in CASES:
        raw = np.load(folder/f'{case}-local.f32.npy')
        query, receipt = insert(raw, nn, cos, mode='standard', check=check)
        replay, _ = insert(raw, nn[[0, 127]], cos[[0, 127]], mode='standard', check=check)
        np.testing.assert_array_equal(query[[0, 127]], replay); assert receipt['fixed_reference_unchanged']
        query = (align(query, transform)-ctx['center'])*ctx['scale']; np.save(folder/f'{case}-free-queries.f64.npy', query)
        reference = (np.load(folder/f'{case}-aligned.f64.npy')-ctx['center'])*ctx['scale']
        records[case]['insertion'] = {key: receipt[key] for key in ['fixed_reference_sha256', 'fixed_reference_unchanged']}
        records[case]['insertion'].update(a=float(receipt['a']), b=float(receipt['b']))
        for panel in PANELS:
            q = query if panel == 'regional1m' else query[ctx['local']]
            result, _ = map_recall(reference, q, *ctx['source'][panel]['1m'], 15, [15, 250, 2000])
            oracle = exhaustive(reference, q, *ctx['source'][panel]['1m'])
            np.testing.assert_allclose(result, oracle, atol=1e-14, rtol=0)
            if panel == 'global': assert np.all(result <= ctx['coverage']['1m'][:, None]+1e-14)
            np.save(folder/f'{case}-free-{panel}-recall.f64.npy', result)
            scores[panel]['new_'+case] = result
            scores[panel]['old_'+case] = np.load(old/f'{case}-free-{panel}-recall.f64.npy')
    recovered_files = {}
    if w == 0:
        failed = H/'monet-continuation-seed-v1'/ctx['key']
        for previous in sorted(failed.glob('*.npy')):
            assert sha(previous) == sha(folder/previous.name), previous.name
            recovered_files[previous.name] = sha(previous)
        assert len(recovered_files) == 16
    write(folder/'complete.json', {'status': 'complete', 'utc': now(), 'dimension': 2, 'window': w, 'seconds': time.monotonic()-started,
          'rows': n, 'parent_fit_receipt_sha256': sha(fit/'complete.json'), 'graph_receipt_sha256': sha(graphroot/'complete.json'),
          'old_score_receipt_sha256': sha(old/'complete.json'), 'alignment': transform, 'cases': records,
          'all_query_distances_independently_recomputed': True, 'parent_and_cores_unchanged': True,
          'failed_first_region_arrays_reproduced_exactly': recovered_files,
          'files': {p.name: sha(p) for p in folder.glob('*.npy')}, 'confirmation_opened': False})
    return scores


def specs():
    return [{'panel': panel, 'effect': effect, 'coefficients': coefficients} for panel in PANELS for effect, coefficients in [
        ('new_block_minus_new_whole', {'new_block_full_unit': 1, 'new_full_unit': -1}),
        ('change_in_block_effect', {'new_block_full_unit': 1, 'new_full_unit': -1, 'old_block_full_unit': -1, 'old_full_unit': 1}),
        ('new_minus_old_block', {'new_block_full_unit': 1, 'old_block_full_unit': -1}),
        ('new_minus_old_whole', {'new_full_unit': 1, 'old_full_unit': -1})]]


def analyze(values):
    design = specs(); regional = []; full = []
    for spec in design:
        arrays = [sum(c*values[w][spec['panel']][case] for case, c in spec['coefficients'].items()) for w in WINDOWS]
        regional.append(np.stack([a.mean(0) for a in arrays])); full.append(np.concatenate(arrays))
    delta = np.concatenate(regional, axis=1); assert delta.shape == (4, 24)
    draws = np.array(list(itertools.product(range(4), repeat=4)), np.uint8); bootstrap = delta[draws].mean(1)
    intervals = np.quantile(bootstrap, [.025/24, 1-.025/24], axis=0).T
    for name, a in [('regional-differences.f64.npy', delta), ('bootstrap-draws.u8.npy', draws), ('bootstrap-exact-regional.f64.npy', bootstrap)]: np.save(OUT/name, a)
    source = np.load(H/'monet-identity-metadata-v1/source.u8.npy', mmap_mode='r'); names = read(H/'monet-identity-metadata-v1/summary.json')['source_names']; results = []
    for i, spec in enumerate(design):
        panel = spec['panel']; labels = []
        for w in WINDOWS:
            ids = np.load(H/f'monet-regional-roles-v1/2d-w{w:02d}/development-fullpos.u32.npy')
            if panel == 'global': ids = ids[np.load(H/f'monet-scale-scores1m-v1/2d-w{w:02d}/global-development-local.u32.npy')]
            labels.extend(source[ids])
        labels = np.array(labels); minimum = 8 if panel == 'global' else 20
        cohorts = {names[int(s)]: {'n': int((labels == s).sum()), 'difference': full[i][labels == s].mean(0).tolist()} for s in np.unique(labels) if (labels == s).sum() >= minimum}
        assert cohorts
        macro = np.mean([v['difference'] for v in cohorts.values()], axis=0)
        mean = regional[i].mean(0); ci = intervals[3*i:3*i+3]; consistent = int((regional[i][:, 0] >= 0).sum())
        result = {**spec, 'difference': mean.tolist(), 'family95_intervals': ci.tolist(), 'source_cohorts': cohorts, 'source_macro_difference': macro.tolist(), 'nonnegative_regions': consistent}
        if spec['effect'] == 'new_block_minus_new_whole':
            gain = mean[0] >= .01 and ci[0, 0] > 0; keep = min(mean[1:]) >= -.01 and min(macro) >= -.02 and consistent >= 3
            result.update(tight_gain_passed=bool(gain), retention_passed=bool(keep), replication_screen_passed=bool(gain and keep))
        results.append(result)
    return {'comparisons': results, 'family_size': 24, 'means': {panel: {case: np.concatenate([values[w][panel][case] for w in WINDOWS]).mean(0).tolist() for case in values[WINDOWS[0]][panel]} for panel in PANELS}}


def run():
    started = time.monotonic(); admitted(OUT, 'monet-continuation-seed-intent-v2.json'); values = {}
    for w in WINDOWS:
        check(); values[w] = region(w)
        write(OUT/'progress.json', {'status': 'replicating_continuation_seed', 'utc': now(), 'completed_regions': len(values), 'total_regions': 4})
    result = analyze(values)
    write(OUT/'summary.json', {'status': 'complete', 'utc': now(), 'seconds': time.monotonic()-started, **result,
          'confirmation_opened': False, 'production_promotion': False,
          'scope': 'Same4 fixed2D1Mparents,cores and512 olddevelopmentqueries/64globalprobes. Only100epoch continuation RNG changes; originalparent fit andinsertionseed remainfixed. Newfamily24 overbothpanels, all256regionalresamples. This is continuation stability, not independent entire-hierarchy or population replication. No bestseed selection. Stronger smaller/default controls remain in original report.'})


if __name__ == '__main__':
    with threadpool_limits(limits=4): run()
