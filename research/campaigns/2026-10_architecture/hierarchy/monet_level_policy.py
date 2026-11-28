"""Fixed zoom-level endpoints, with two new 300N flat controls."""
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing as mp
import os
import time
import numba
import numpy as np
from threadpoolctl import threadpool_limits
from hierarchy_common import H, read, write, now, sha, checked, guard
from monet_zoom_scores import bound_record, map_recall, exhaustive, paired_bootstrap
from monet_scale_scores import remap_truth
from monet_pinned_core import fuzzy_graph, continue_layout
from monet_fit_canary import similarity
from umap_frozen_transform import insert, VENDOR

OUT = H/'monet-level-policy-v1'
OLD = H/'monet-free-zoom-scores-v1'
CASES = ['coarse200', 'whole300_restart', 'whole300_long', 'source_levels', 'parent_levels']
PANELS = ['regional', 'global']

def check(): guard(float(os.environ['HIERARCHY_STUDY_DEADLINE']))

def region(spec):
    with threadpool_limits(limits=4): return region_impl(*spec)

def region_impl(d, w):
    tick = time.monotonic(); check(); key = f'{d}d-w{w:02d}'; folder = OUT/key; folder.mkdir()
    bindings = {}
    def load(path):
        bindings[str(path)] = sha(path); return np.load(path)
    graphroot = H/'monet-local-graphs-v1'/key
    parent = H/'monet-parent-fits-v1'/key
    whole = H/'monet-full-context-fits-v1'/key/'whole100'
    childfit = H/'monet-hierarchy-fits-v1'/key
    for p in [graphroot, parent, whole, childfit, OLD/key]:
        bound_record(p); bindings[str(p/'complete.json')] = sha(p/'complete.json')
    roles = H/'monet-regional-roles-v1'/key
    rr = read(roles/'roles.json'); bindings[str(roles/'roles.json')] = sha(roles/'roles.json')
    for n, digest in rr['files'].items(): checked(roles/n, digest)
    ids = load(roles/'reference-fullpos.u32.npy'); qids = load(roles/'development-fullpos.u32.npy'); n = len(ids)
    regional = [load(graphroot/p) for p in ['truth-indptr.u32.npy', 'truth-indices.u32.npy', 'truth-weights.f64.npy']]
    nn = load(graphroot/'development-nearest.i32.npy'); cos = load(graphroot/'development-cosine.f64.npy')
    oldlocal = load(OLD/key/'global-development-local.u32.npy').astype(int)
    gs = read(H/'monet-global-coverage-v1/query-roles.json')
    selected = np.array([i for i, r in enumerate(gs) if r['dimension'] == d and r['window'] == w])
    assert len(selected) == 16
    np.testing.assert_array_equal(qids[oldlocal], load(H/'monet-global-coverage-v1/query-fullpos.u32.npy')[selected])
    globaltruth, coverage = remap_truth(ids, load(H/'monet-global-coverage-v1/truth-indices.u32.npy'), load(H/'monet-global-coverage-v1/truth-weights.f64.npy'), load(H/'monet-global-coverage-v1/truth-indptr.u32.npy'), selected)
    coarse = load(whole/'local.f32.npy'); prefix = load(parent/'parent100-local.f32.npy')
    assert coarse.shape == prefix.shape == (n, d)
    knn = load(graphroot/'neighbors-with-self.i32.npy'); dist = load(graphroot/'cosdist-with-self.f32.npy')
    numba.set_num_threads(4); graph, _, _ = fuzzy_graph(knn, dist, 2026101943+100*d+w)
    scores = {p: {} for p in PANELS}; fits = {}; geometry = []
    for panel in PANELS:
        scores[panel]['coarse200'] = load(OLD/key/f'whole100-{panel}-recall.f64.npy')
        for case, source in [('source_levels', 'source_zoom1'), ('parent_levels', 'parent_zoom1')]:
            a = scores[panel]['coarse200'].copy(); a[:, 0] = load(OLD/key/f'{source}-{panel}-recall.f64.npy')[:, 0]
            scores[panel][case] = a
    childrows = 0; childepochs = 0; coarse_radius = np.sqrt(np.mean(np.sum((coarse.astype(float)-coarse.mean(0, dtype=float))**2, axis=1)))
    for j in range(4):
        p = childfit/f'child{j}'; cr = bound_record(p); bindings[str(p/'complete.json')] = sha(p/'complete.json')
        raw = load(p/'local.f32.npy'); rows = load(H/'monet-child-graphs-v2'/key/f'child{j}/parent-indices.u32.npy')
        assert len(raw) == cr['rows'] == len(rows) and cr['epochs'] == 71 and not cr['query_features_used_in_fit']
        childrows += len(rows); childepochs += len(rows)*71
        aligned, transform = similarity(raw, coarse[rows], np.ones(len(rows)))
        displacement = np.linalg.norm(aligned-coarse[rows], axis=1)/coarse_radius
        geometry.append({'child': j, 'rows': len(rows), 'transform': transform,
                         'normalized_displacement': {'rms': float(np.sqrt(np.mean(displacement**2))), 'median': float(np.median(displacement)), 'p95': float(np.quantile(displacement,.95)), 'max': float(displacement.max())}})
    assert childepochs <= n*100
    for case, initial, epochs, seed in [('whole300_restart', coarse, 100, 2026102111+100*d+w), ('whole300_long', prefix, 200, 2026102111+100*d+w+100000)]:
        check(); numba.set_num_threads(4)
        raw, fit = continue_layout(initial, graph, epochs, seed, None, check, negative_range=200000, negative_scale=None, adaptation_samples=128)
        numba.set_num_threads(1)
        q, placement = insert(raw, nn, cos, mode='standard', check=check)
        assert placement['fixed_reference_unchanged']
        np.save(folder/f'{case}-reference.f32.npy', raw); np.save(folder/f'{case}-queries.f32.npy', q)
        fits[case] = {'seed': seed, 'initial_path': str(whole/'local.f32.npy' if case == 'whole300_restart' else parent/'parent100-local.f32.npy'), 'fit': fit, 'total_row_epochs': n*300, 'query_updates': 100, 'query_negative_sample_rate': 60, 'query_seed': 42, 'fixed_reference_unchanged': True}
        for panel, choose, truth in [('regional', np.arange(128), regional), ('global', oldlocal, globaltruth)]:
            value, _ = map_recall(raw, q[choose], *truth, 15, [15,250,2000])
            np.testing.assert_allclose(value, exhaustive(raw.astype(float), q[choose], *truth), atol=1e-14, rtol=0)
            scores[panel][case] = value
    for panel in PANELS:
        for case in CASES: np.save(folder/f'{case}-{panel}-recall.f64.npy', scores[panel][case])
    receipt = {'status': 'complete', 'utc': now(), 'dimension': d, 'window': w, 'rows': n, 'child_rows_including_overlap': childrows, 'child_row_epochs': childepochs, 'hierarchy_row_epochs': 200*n+childepochs, 'flat_row_epochs': 300*n, 'budget_slack_row_epochs': 100*n-childepochs, 'coarse_RMS_radius': float(coarse_radius), 'transition': geometry, 'fits': fits,
               'coordinate_payload_bytes': (n+childrows)*d*4, 'identity_payload_bytes': (n+childrows)*4, 'query_placements_for_both_levels': 2, 'fine_training_initialization': 'parent100 prefix; not retrained from coarse200', 'query_features_used_in_fit': False,
               'input_bindings': bindings, 'files': {p.name: sha(p) for p in folder.glob('*.npy')}, 'seconds': time.monotonic()-tick}
    write(folder/'complete.json', receipt); return d, w, scores, receipt

def analyze(values):
    plan = read(H/'monet-level-policy-prespec-v1.json'); specs = plan['family']['specifications']
    deltas = [np.stack([(values[x['dimension']][w][x['panel']][x['candidate']]-values[x['dimension']][w][x['panel']][x['control']]).mean(0) for w in range(16)]) for x in specs]
    delta = np.concatenate(deltas, axis=1); assert delta.shape == (16,72)
    boot = paired_bootstrap(delta, 100000, 2026102011, check); intervals = np.quantile(boot, [.025/72,1-.025/72], axis=0).T
    np.save(OUT/'regional-differences.f64.npy', delta); np.save(OUT/'bootstrap-regional-differences.f64.npy', boot)
    source = np.load(H/'monet-identity-metadata-v1/source.u8.npy', mmap_mode='r'); names = read(H/'monet-identity-metadata-v1/summary.json')['source_names']; results = []
    for i, spec in enumerate(specs):
        d, panel, case, control = [spec[x] for x in ['dimension','panel','candidate','control']]
        labels = []; changes = []
        for w in range(16):
            key = f'{d}d-w{w:02d}'; lab = source[np.load(H/'monet-regional-roles-v1'/key/'development-fullpos.u32.npy')]
            if panel == 'global': lab = lab[np.load(OLD/key/'global-development-local.u32.npy')]
            labels.append(lab); changes.append(values[d][w][panel][case]-values[d][w][panel][control])
        labels = np.concatenate(labels); changes = np.concatenate(changes); minimum = 20 if panel == 'regional' else 8
        cohorts = {names[int(k)]: {'n': int((labels == k).sum()), 'difference': changes[labels == k].mean(0).tolist()} for k in np.unique(labels) if (labels == k).sum() >= minimum}
        macro = np.mean([v['difference'] for v in cohorts.values()], axis=0) if cohorts else None
        mean = deltas[i].mean(0); ci = intervals[3*i:3*i+3]; nonnegative = int((deltas[i][:,0] >= 0).sum())
        tight = bool(mean[0] >= .01 and ci[0,0] > 0)
        retention = bool(cohorts and min(mean[1:]) >= -.01 and min(macro) >= -.02 and nonnegative >= 12)
        results.append({**spec, 'difference': mean.tolist(), 'family95_intervals': ci.tolist(), 'source_cohorts': cohorts, 'source_macro_difference': None if macro is None else macro.tolist(), 'nonnegative_regions': nonnegative, 'cohort_minimum_rows': minimum, 'tight_gain_passed': tight, 'retention_passed': retention, 'screen_passed': tight and retention})
    leads = {str(d): all(x['screen_passed'] for x in results if x['dimension'] == d and x['candidate'] == 'source_levels' and x['control'] != 'coarse200') for d in [2,3]}
    return {'family_size':72, 'bootstrap_draws':100000, 'bootstrap_seed':2026102011, 'comparisons':results, 'primary_dimension_lead':leads,
            'means':{str(d):{panel:{case:np.concatenate([values[d][w][panel][case] for w in range(16)]).mean(0).tolist() for case in CASES} for panel in PANELS} for d in [2,3]}}

def run():
    tick=time.monotonic(); plan=read(H/'monet-level-policy-intent-v1.json'); write(OUT/'contract.json',plan)
    for p,digest in plan['input_sha256'].items(): checked(p,digest)
    for n,digest in read(VENDOR/'manifest.json').items(): checked(VENDOR/n,digest)
    assert time.time() < read(H/'contract.json')['confirmation_selection_cutoff_timestamp']
    values={2:{},3:{}}; records=[]
    with ProcessPoolExecutor(max_workers=2,mp_context=mp.get_context('spawn')) as pool:
        futures=[pool.submit(region,(d,w)) for d in [2,3] for w in range(16)]
        for future in as_completed(futures):
            d,w,score,record=future.result(); values[d][w]=score; records.append(record)
            write(OUT/'progress.json',{'status':'fitting300Ncontrols_and_level_endpoints','utc':now(),'completed_regions':len(records),'total_regions':32})
    result=analyze(values)
    write(OUT/'summary.json',{'status':'complete','utc':now(),'seconds':time.monotonic()-tick,**result,'regions':sorted(records,key=lambda r:(r['dimension'],r['window'])),'files':{p.name:sha(p) for p in OUT.glob('*.npy')},'confirmation_opened':False,'production_promotion':False,'scope':'Exposed-development regional two-level endpoints, not one static map or nested neighbor ranking; no fresh confirmation admitted.'})

if __name__=='__main__':
    with threadpool_limits(limits=4): run()
