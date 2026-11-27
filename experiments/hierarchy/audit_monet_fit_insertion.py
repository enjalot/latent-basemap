"""Independent checks of training-probe identities, source truth and reinsertion."""
import time
from pathlib import Path
import numba
import numpy as np
from threadpoolctl import threadpool_limits
from hierarchy_common import H, read, write, now, sha
import audit_comparisons as audit
from monet_followup_common import data, WINDOWS
from monet_fit_insertion_diagnostic import gather
from umap_frozen_transform import wrapper_single

OUT = H/'monet-fit-insertion-audit-v1'
STUDY = H/'monet-fit-insertion-diagnostic-v1'
PANELS = ['uniform1m_training', 'inner_outer_core_training']
CASES = ['parent100', 'full200', 'default200', 'full_unit', 'block_full_unit']


def recall(reference, query, excluded, indices, weights):
    distances = np.sqrt(np.einsum('ij,ij->i', reference-query, reference-query))
    distances[excluded] = np.inf; ordered = np.sort(distances); results = []
    for budget in [15, 250, 2000]:
        threshold = ordered[budget-1]; tolerance = 8*np.finfo(np.float64).eps*max(1., threshold)
        low = int(np.searchsorted(ordered, threshold-tolerance, side='right')) if threshold-tolerance >= 0 else 0
        high = int(np.searchsorted(ordered, threshold+tolerance, side='right'))
        assert low < budget <= high
        credits = [1. if distances[i] <= threshold-tolerance else (budget-low)/(high-low) if distances[i] <= threshold+tolerance else 0. for i in indices]
        results.append(sum(float(w)*float(c) for w, c in zip(weights, credits))/15)
    return results


def run():
    start = time.monotonic(); plan = read(H/'monet-fit-insertion-audit-intent-v1.json'); write(OUT/'contract.json', plan)
    while not (STUDY/'terminal.json').exists(): audit.check(); time.sleep(5)
    summary = audit.terminal(STUDY)
    for path, digest in plan['input_sha256'].items(): audit.bind(path, digest)
    intent = read(H/'monet-fit-insertion-diagnostic-intent-v1.json')
    values = {2: {}, 3: {}}; labels = {2: {p: [] for p in PANELS}, 3: {p: [] for p in PANELS}}
    source_meta = np.load(H/'monet-identity-metadata-v1/source.u8.npy', mmap_mode='r'); audit.bind(H/'monet-identity-metadata-v1/source.u8.npy')
    names = read(H/'monet-identity-metadata-v1/summary.json')['source_names']; source_checks = 0; distance_checks = 0; public_checks = 0
    for d in [2, 3]:
        for w in WINDOWS:
            ctx = data(d, w); folder = STUDY/ctx['key']; record = audit.receipt(folder)
            for root in [ctx['graph'], ctx['fit'], ctx['old']]: audit.receipt(root)
            rows = np.load(folder/'probe-local.u32.npy'); fullpos = np.load(folder/'probe-fullpos.u32.npy')
            np.testing.assert_array_equal(ctx['ids']['1m'][rows], fullpos)
            panel = {p: np.load(folder/f'{p}-union-rows.u32.npy') for p in PANELS}
            np.testing.assert_array_equal(rows[panel[PANELS[0]]], np.load(ctx['graph']/'audit-query-local.u32.npy'))
            original = np.load(H/f'monet-scale-geometry/clip4m-{d}d/full103m-nearest50k.u32.npy')[w]
            rng = np.random.default_rng(2026101988+d*100+w); expected = []
            for rawband in [original[:25000], original[25000:]]:
                valid = rawband[np.isin(rawband, ctx['ids']['48k'])]; expected.extend(rng.choice(valid, 64, replace=False).tolist())
            np.testing.assert_array_equal(fullpos[panel[PANELS[1]]], expected)
            assert len(np.unique(rows)) == len(rows) and len(np.unique(expected)) == 128
            np.testing.assert_array_equal(np.load(folder/'source-cohort.u8.npy'), source_meta[fullpos])
            for p in PANELS: labels[d][p].append(source_meta[fullpos[panel[p]]])
            offsets = np.load(folder/'truth-indptr.u32.npy'); truth = np.load(folder/'truth-indices.u32.npy'); mass = np.load(folder/'truth-weights.f64.npy')
            nearest = np.load(folder/'nearest.i32.npy'); cosine = np.load(folder/'cosine.f64.npy'); boundary = np.load(folder/'truth-boundary.f64.npy')
            assert nearest.shape == (len(rows), 30) and offsets.shape == (len(rows)+1,)
            for q, row in enumerate(rows):
                lo, hi = offsets[q:q+2]; assert row not in truth[lo:hi] and row not in nearest[q]
                assert len(np.unique(nearest[q])) == 30 and abs(mass[lo:hi].sum()-15) < 1e-10
            features = gather(ctx['ids']['1m'])
            import hashlib
            assert hashlib.sha256(memoryview(features).cast('B')).hexdigest() == record['source_vector_sha256'] == read(ctx['graph']/'complete.json')['reference_vectors_sha256']
            probes = np.unique(np.linspace(0, len(rows)-1, 8, dtype=int))
            for q in probes:
                audit.check(); scores = np.einsum('nd,d->n', features, features[rows[q]], dtype=np.float64); scores[rows[q]] = -np.inf
                threshold = np.partition(scores, len(scores)-15)[len(scores)-15]
                strict = np.flatnonzero(scores > threshold+1e-12); band = np.flatnonzero(abs(scores-threshold) <= 1e-12)
                lo, hi = offsets[q:q+2]; np.testing.assert_array_equal(np.r_[strict, band], truth[lo:hi])
                expected = np.r_[np.ones(len(strict)), np.full(len(band), (15-len(strict))/len(band))]
                np.testing.assert_allclose(expected, mass[lo:hi], atol=1e-14, rtol=0)
                assert abs(threshold-boundary[q]) <= 1e-12
                np.testing.assert_allclose(scores[nearest[q]], cosine[q], atol=1e-12, rtol=0)
                np.testing.assert_allclose(np.sort(np.partition(scores, -30)[-30:])[::-1], cosine[q], atol=1e-12, rtol=0)
                source_checks += 1
            del features
            np.testing.assert_array_equal(np.load(folder/'graph-recovery.f64.npy')[panel[PANELS[0]]], np.load(ctx['graph']/'audit-recall.f64.npy'))
            values[d][w] = {p: {} for p in PANELS}
            native = (ctx['native']['1m']-ctx['center'])*ctx['scale']
            for p in PANELS:
                array = np.load(folder/f'{p}-native_fitted-recall.f64.npy'); values[d][w][p]['native_fitted'] = array
                for local in [1, 37, 83, 126]:
                    q = int(panel[p][local]); lo, hi = offsets[q:q+2]
                    audit.close(recall(native, native[rows[q]], rows[q], truth[lo:hi], mass[lo:hi]), array[local]); distance_checks += 1
            for case in CASES:
                raw = np.load(ctx['fit']/f'{case}-local.f32.npy'); a = ctx['fr']['cases'][case]['alignment']
                assert hashlib.sha256(memoryview(raw).cast('B')).hexdigest() == record['cases'][case]['reference_raw_sha256']
                aligned = (a['scale']*raw.astype(np.float64)) @ np.asarray(a['rotation'])+a['offset']
                np.testing.assert_array_equal(aligned, np.load(ctx['fit']/f'{case}-aligned.f64.npy'))
                reference = (aligned-ctx['center'])*ctx['scale']; fitted = np.load(folder/f'{case}-fitted-canonical.f64.npy')
                np.testing.assert_array_equal(reference[rows], fitted)
                reinsert_raw = np.load(folder/f'{case}-reinsertion-raw.f32.npy'); reinserted = np.load(folder/f'{case}-reinsertion-canonical.f64.npy')
                projected = ((a['scale']*reinsert_raw.astype(np.float64)) @ np.asarray(a['rotation'])+a['offset']-ctx['center'])*ctx['scale']
                np.testing.assert_array_equal(projected, reinserted)
                for q in [1, 17, len(rows)-1]:
                    audit.check(); removed = int(rows[q]); fixed = np.concatenate([raw[:removed], raw[removed+1:]], axis=0)
                    old = nearest[q:q+1]; mapped = np.where(old < removed, old, old-1).astype(np.int32)
                    public = wrapper_single(fixed, mapped, cosine[q:q+1]); np.testing.assert_array_equal(public[0], reinsert_raw[q]); public_checks += 1
                for placement, query in [('fitted', fitted), ('reinserted', reinserted)]:
                    for p in PANELS:
                        key = case+'_'+placement; array = np.load(folder/f'{p}-{key}-recall.f64.npy'); assert array.shape == (128, 3)
                        values[d][w][p][key] = array
                        for local in [1, 37, 83, 126]:
                            q = int(panel[p][local]); lo, hi = offsets[q:q+2]
                            audit.close(recall(reference, query[q], rows[q], truth[lo:hi], mass[lo:hi]), array[local]); distance_checks += 1
            write(OUT/'progress.json', {'status': 'independent_training_probe_and_reinsertion_audit', 'utc': now(), 'region': ctx['key'],
                  'source_full_reference_witnesses': source_checks, 'map_full_distance_witnesses': distance_checks, 'new_public_insertion_witnesses': public_checks})
        for p in PANELS: labels[d][p] = np.concatenate(labels[d][p])
    specifications = intent['family']['specifications']; assert len(specifications)*3 == summary['family_size'] == 108
    deltas = []; full = []
    for spec, reported in zip(specifications, summary['comparisons']):
        for k, v in spec.items(): assert reported[k] == v
        chunks = [sum(c*values[spec['dimension']][w][spec['panel']][key] for key, c in spec['coefficients'].items()) for w in WINDOWS]
        deltas.append(np.stack([a.mean(0) for a in chunks])); full.append(np.concatenate(chunks))
    delta = np.concatenate(deltas, axis=1); draws = np.indices((4, 4, 4, 4)).reshape(4, -1).T
    np.testing.assert_array_equal(delta, np.load(STUDY/'regional-differences.f64.npy')); np.testing.assert_array_equal(draws, np.load(STUDY/'bootstrap-draws.u8.npy'))
    bootstrap = np.load(STUDY/'bootstrap-exact-regional.f64.npy')
    for i, rows in enumerate(draws): audit.close(sum(delta[j] for j in rows)/4, bootstrap[i])
    ci = np.quantile(bootstrap, [.025/108, 1-.025/108], axis=0).T; leads = []
    for i, item in enumerate(summary['comparisons']):
        mean = deltas[i].mean(0); interval = ci[3*i:3*i+3]; audit.close(mean, item['difference']); audit.close(interval, item['family95_intervals'])
        lab = labels[item['dimension']][item['panel']]; expected_cohorts = []
        for s in np.unique(lab):
            take = lab == s
            if take.sum() < 20: continue
            name = names[int(s)]; expected_cohorts.append(name); recorded = item['source_cohorts_min20'][name]
            assert recorded['n'] == int(take.sum()); audit.close(full[i][take].mean(0), recorded['difference'])
        assert set(expected_cohorts) == set(item['source_cohorts_min20'])
        lead = bool(item['effect'] == 'fitted_minus_reinserted' and mean[0] >= .02 and interval[0, 0] > 0)
        assert lead == item['placement_loss_lead']
        if lead: leads.append(specifications[i])
    for d in [2, 3]:
        for p in PANELS:
            for case, expected in summary['means'][str(d)][p].items(): audit.close(np.concatenate([values[d][w][p][case] for w in WINDOWS]).mean(0), expected)
        for case, expected in summary['old_unseen_regional_means_context_only'][str(d)].items():
            actual = np.concatenate([np.load(H/f'monet-scale-scores1m-v1/{d}d-w{w:02d}/{case}-free-regional1m-recall.f64.npy') for w in WINDOWS]).mean(0); audit.close(actual, expected)
    for path in STUDY.glob('*.npy'): audit.bind(path)
    assert not summary['confirmation_opened'] and not summary['production_promotion']
    write(OUT/'bindings.json', audit.BINDINGS)
    write(OUT/'summary.json', {'status': 'complete', 'utc': now(), 'seconds_including_queue': time.monotonic()-start,
          'bound_artifacts': len(audit.BINDINGS), 'bindings_sha256': sha(OUT/'bindings.json'),
          'independent_source_full_reference_witnesses': source_checks, 'independent_map_full_distance_witnesses': distance_checks,
          'new_public_insertion_witnesses': public_checks, 'all108metrics_and256regional_draws_reproduced': True,
          'placement_loss_leads': leads, 'maximum_metric_arithmetic_difference': audit.MAX_ERROR,
          'confirmation_opened': False, 'production_promotion': False,
          'scope': 'Independent probe selection/source hashes/self exclusions/fullsource andmapwitnesses/publicinsertion/geometry/cohorts/108family checks. Transductive mechanism only; allmaps were fitted including these probes. Originalunseen means descriptive, notpaired.'})


if __name__ == '__main__':
    numba.set_num_threads(1)
    with threadpool_limits(limits=2): run()
