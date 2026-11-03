"""Matched global-within-parent placement for full-context block experiments."""
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing as mp
import os
from pathlib import Path
import time
import numba
import numpy as np
from threadpoolctl import threadpool_limits
from hierarchy_common import H, read, write, now, sha, checked, guard
from monet_pinned_core import align
from monet_zoom_scores import bound_record, exhaustive, map_recall, paired_bootstrap, totalcap, scalar_cap
from umap_frozen_transform import insert, VENDOR
from monet_roles import header

OUT = H/'monet-full-context-scores-v1'
FITS = H/'monet-full-context-fits-v1'
ROLES = H/'monet-regional-roles-v1'
REGIONS = H/'monet-local-graphs-v1'
S = Path('/data/latent-basemap/sandbox')
CASES = ['whole100', 'whole50x2', 'block100', 'block50x2']
CONTROLS = ['whole100', 'whole50x2', 'flat200']
CANDIDATES = ['block100', 'block50x2']
BUDGETS = [15, 250, 2000]


def check():
    guard(float(os.environ['HIERARCHY_STUDY_DEADLINE']))


def region(spec):
    numba.set_num_threads(1)
    with threadpool_limits(limits=1): return region_impl(*spec)


def region_impl(d, w):
    check(); started = time.monotonic(); key = f'{d}d-w{w:02d}'; folder = OUT/key; folder.mkdir()
    fit = FITS/key; fr = bound_record(fit)
    parent = H/'monet-parent-fits-v1'/key; pr = bound_record(parent)
    checked(parent/'complete.json', fr['parent_receipt_sha256'])
    graph = REGIONS/key; gr = bound_record(graph); checked(graph/'complete.json', fr['graph_receipt_sha256'])
    role = read(ROLES/key/'roles.json')
    for name, digest in role['files'].items(): checked(ROLES/key/name, digest)
    ids = np.load(ROLES/key/'reference-fullpos.u32.npy'); qids = np.load(ROLES/key/'development-fullpos.u32.npy')
    path = S/('monet-clip-fullcorpus-proj-4m-20260905' if d == 2 else 'monet-clip-fullcorpus-proj-4m-3d-20260905')/'coords.f32.npy'
    mm = np.load(path, mmap_mode='r'); native = mm[ids].astype(np.float64); nq = mm[qids].astype(np.float64); del mm
    center = native.mean(0); scale = 10/abs(native-center).max(); base = ((nq-center)*scale).astype(np.float32)
    frame = read(H/f'monet-hierarchy-scores-v1/{key}/parent100/complete.json')
    np.testing.assert_array_equal(center, frame['canonical_center']); assert scale == frame['canonical_scale']
    owner = np.load(fit/'complete-owner.i8.npy'); assert owner.shape == (len(ids),) and owner.min() >= 0 and owner.max() < 4
    nn = np.load(graph/'development-nearest.i32.npy'); cosine = np.load(graph/'development-cosine.f64.npy')
    dd = np.load(graph/'cosdist-with-self.f32.npy')
    offsets = np.load(graph/'truth-indptr.u32.npy'); truth = np.load(graph/'truth-indices.u32.npy'); mass = np.load(graph/'truth-weights.f64.npy')
    transform = pr['alignment']['parent100']; old = H/f'monet-zoom-scores-v1/{key}/standard'; oldr = bound_record(old)
    scores = {'flat200': np.load(old/'flat200-recall.f64.npy')}
    np.testing.assert_allclose(scores['flat200'].mean(0), oldr['means']['flat200'], atol=1e-14, rtol=0)
    records = {'flat200': {'reused_qualified_control': True, 'source_receipt_sha256': sha(old/'complete.json')}}
    for case in CASES:
        check(); tick = time.monotonic(); path = fit/case; rec = bound_record(path)
        assert rec['alignment'] == transform and rec['total_row_epochs_with_parent'] == 200*len(ids)
        raw = np.load(path/'local.f32.npy'); aligned = align(raw, transform)
        np.testing.assert_array_equal(aligned, np.load(path/'aligned.f64.npy'))
        if rec['blocked']:
            for stage in range(len(rec['schedule'])):
                rebuild = np.empty_like(raw)
                for j in range(4): rebuild[owner == j] = np.load(path/f'stage{stage}-core{j}.f32.npy')
                np.testing.assert_array_equal(rebuild, np.load(path/f'stage{stage}-local.f32.npy'))
            np.testing.assert_array_equal(rebuild, raw)
        query, audit = insert(raw, nn, cosine, mode='standard', reference_distances=dd, check=check)
        proposed = ((align(query, transform)-center)*scale).astype(np.float32)
        canonical, clipped = totalcap(base, proposed)
        np.testing.assert_allclose(scalar_cap(base, proposed), canonical, atol=2e-6, rtol=1e-7)
        replay, _ = insert(raw, nn[[0, 127]], cosine[[0, 127]], mode='standard', reference_distances=dd, check=check)
        np.testing.assert_array_equal(replay, query[[0, 127]])
        reference = (aligned-center)*scale
        scores[case], ties = map_recall(reference, canonical, offsets, truth, mass, 15, BUDGETS)
        independent = exhaustive(reference, canonical, offsets, truth, mass)
        np.testing.assert_allclose(independent, scores[case], atol=1e-14, rtol=0)
        np.save(folder/f'{case}-queries.f32.npy', canonical)
        records[case] = {'seconds': time.monotonic()-tick, 'clipped': int(clipped.sum()),
                         'fixed_reference_unchanged': audit['fixed_reference_unchanged'], 'independent_batch_exact': True,
                         'all128_exhaustive_map_witness_max_error': float(abs(independent-scores[case]).max()),
                         'map_ties': ties, 'all_blocked_stage_assemblies_exact': bool(rec['blocked']),
                         'fit_receipt_sha256': sha(path/'complete.json')}
    for name, array in scores.items(): np.save(folder/f'{name}-recall.f64.npy', array)
    result = {'status': 'complete', 'utc': now(), 'dimension': d, 'window': w, 'seconds': time.monotonic()-started,
              'means': {name: array.mean(0).tolist() for name, array in scores.items()}, 'measurements': records,
              'fit_receipt_sha256': sha(fit/'complete.json'), 'source_graph_receipt_sha256': sha(graph/'complete.json'),
              'roles_receipt_sha256': sha(ROLES/key/'roles.json'),
              'files': {p.name: sha(p) for p in folder.glob('*.npy')}, 'confirmation_quality_opened': False}
    write(folder/'complete.json', result); return d, w, scores, result


def analyze(values, plan):
    contrasts = [(d, case, control) for d in [2, 3] for case in CANDIDATES for control in CONTROLS]
    changes = [np.stack([(values[d][w][case]-values[d][w][control]).mean(0) for w in range(16)]) for d, case, control in contrasts]
    delta = np.concatenate(changes, axis=1); assert delta.shape == (16, 36)
    seed = plan['bootstrap_seed']; boot = paired_bootstrap(delta, 100000, seed, check)
    intervals = np.quantile(boot, [.025/36, 1-.025/36], axis=0).T
    rng = np.random.default_rng(seed); replay = delta[rng.integers(0, 16, size=(256, 16))].mean(1)
    np.testing.assert_allclose(replay, boot[:256], atol=1e-14, rtol=0)
    np.save(OUT/'regional-differences.f64.npy', delta); np.save(OUT/'bootstrap-regional-differences.f64.npy', boot)
    source = np.load(H/'monet-identity-metadata-v1/source.u8.npy', mmap_mode='r')
    source_names = read(H/'monet-identity-metadata-v1/summary.json')['source_names']
    labels = {d: np.concatenate([source[np.load(ROLES/f'{d}d-w{w:02d}/development-fullpos.u32.npy')] for w in range(16)]) for d in [2, 3]}
    results = []
    for i, (d, case, control) in enumerate(contrasts):
        mean = changes[i].mean(0); ci = intervals[i*3:i*3+3]
        query = np.concatenate([values[d][w][case]-values[d][w][control] for w in range(16)])
        cohort = {source_names[int(s)]: {'n': int((labels[d] == s).sum()), 'difference': query[labels[d] == s].mean(0).tolist()}
                  for s in np.unique(labels[d]) if (labels[d] == s).sum() >= 20}
        macro = np.mean([r['difference'] for r in cohort.values()], axis=0); nonnegative = int((changes[i][:, 0] >= 0).sum())
        gain = mean[0] >= .01 and ci[0, 0] > 0
        retain = min(mean[1:]) >= -.01 and min(macro) >= -.02 and nonnegative >= 12
        results.append({'dimension': d, 'candidate': case, 'control': control, 'difference': mean.tolist(),
              'family95_intervals': ci.tolist(), 'source_cohorts': cohort, 'source_macro_difference': macro.tolist(),
              'nonnegative_regions': nonnegative, 'tight_gain_passed': bool(gain), 'retention_passed': bool(retain),
              'screen_passed': bool(gain and retain)})
    return {'means': {str(d): {case: np.concatenate([values[d][w][case] for w in range(16)]).mean(0).tolist()
                     for case in ['flat200', *CASES]} for d in [2, 3]}, 'comparisons': results,
            'family_size': 36, 'bootstrap_draws': 100000, 'bootstrap_seed': seed,
            'bootstrap256draw_independent_max_error': float(abs(replay-boot[:256]).max())}


def run():
    started = time.monotonic(); plan = read(H/'monet-full-context-score-intent-v1.json'); write(OUT/'contract.json', plan)
    while not (FITS/'terminal.json').exists():
        check(); write(OUT/'progress.json', {'status': 'waiting_for_fullcontext_fit_exit', 'utc': now()}); time.sleep(5)
    assert read(FITS/'terminal.json')['status'] == 'complete'
    for path, digest in plan['input_sha256'].items(): checked(path, digest)
    for name, digest in read(VENDOR/'manifest.json').items(): checked(VENDOR/name, digest)
    headers = read(ROLES/'summary.json')['map_headers']
    for record in headers: assert header(Path(record['path'])) == record
    records = []; values = {2: {}, 3: {}}
    with ProcessPoolExecutor(max_workers=2, mp_context=mp.get_context('spawn')) as pool:
        futures = [pool.submit(region, (d, w)) for d in [2, 3] for w in range(16)]
        for future in as_completed(futures):
            d, w, scores, record = future.result(); values[d][w] = scores; records.append(record)
            write(OUT/'progress.json', {'status': 'scoring_full_parent_context', 'utc': now(),
                  'completed_regions': len(records), 'total_regions': 32, 'seconds': time.monotonic()-started})
    result = analyze(values, plan)
    for record in headers: assert header(Path(record['path'])) == record
    write(OUT/'summary.json', {'status': 'complete', 'utc': now(), 'seconds': time.monotonic()-started, **result,
          'regions': sorted(records, key=lambda r: (r['dimension'], r['window'])), 'confirmation_quality_opened': False,
          'bootstrap_unit': '16preselected regional paired means perdimension,notcorpusprobabilitysample',
          'scope': 'Same4096developmentqueries,regionaltruth. All4newarms sharefullregional sourcequerysearch andstandardUMAPinsertion/nativecap5. Completecontext is withinparentregion, not103M globalcontext. Allarms200Nrowepochs;walltime/context cost separatelymeasured.'})


if __name__ == '__main__':
    numba.set_num_threads(1)
    with threadpool_limits(limits=4): run()
