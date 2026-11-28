"""Equal-update disjoint cores with geometric, source-graph or complete context."""
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing as mp
import os
import time
import numpy as np
from threadpoolctl import threadpool_limits
from hierarchy_common import H, read, write, now, sha, checked, guard
from monet_pinned_core import fuzzy_graph, align
from monet_full_context_core import continue_core
from monet_fit_canary import VENDOR
from monet_zoom_scores import bound_record

OUT = H/'monet-halo-fits-v1'
PARENT = H/'monet-scale-fits1m-v1'
GRAPH = H/'monet-scale-graphs1m-v1'
HALO = H/'monet-graph-halos-v1'
CASES = ['geometry', 'sourcegraph', 'fullcontext16']


def check(): guard(float(os.environ['HIERARCHY_STUDY_DEADLINE']))


def fit(spec):
    with threadpool_limits(limits=1): return fit_impl(*spec)


def fit_impl(d, case):
    started = time.monotonic(); key = f'{d}d-w00'; parent_root = PARENT/key
    while not (parent_root/'complete.json').exists():
        check()
        if (PARENT/'terminal.json').exists(): assert read(PARENT/'terminal.json')['status'] == 'complete'
        time.sleep(5)
    pr = bound_record(parent_root); assert pr['actual1M_allcore_whole_3epoch_bitexact']
    halo_root = HALO/key; hr = bound_record(halo_root); assert hr['training_affinity_gain_gate_passed']
    gr = bound_record(GRAPH/key); assert gr['training_admitted'] and gr['graph_gate_passed']
    checked(GRAPH/key/'complete.json', pr['graph_receipt_sha256'])
    checked(GRAPH/key/'complete.json', hr['source_graph_receipt_sha256'])
    parent = np.load(parent_root/'parent100-local.f32.npy'); transform = pr['cases']['parent100']['alignment']
    np.testing.assert_array_equal(align(parent, transform), np.load(parent_root/'parent100-aligned.f64.npy'))
    owner = np.load(halo_root/'core-owner.i8.npy'); n = len(parent)
    assert len(owner) == n and set(np.unique(owner)) == set(range(16))
    knn = np.load(GRAPH/key/'neighbors-with-self.i32.npy'); distances = np.load(GRAPH/key/'cosdist-with-self.f32.npy')
    graph, _, _ = fuzzy_graph(knn, distances, pr['fit_seed'])
    folder = OUT/key/case; folder.mkdir(parents=True)
    assembled = parent.copy(); seen = np.zeros(n, np.uint8); records = []
    total_mass = 0.; retained_mass = 0.; maximum_weight = graph.data.max()
    for j in range(16):
        check(); core = np.flatnonzero(owner == j).astype(np.int32)
        context = np.arange(n, dtype=np.uint32) if case == 'fullcontext16' else np.load(halo_root/f'{case}-child{j:02d}.u32.npy')
        assert len(np.unique(context)) == len(context) and np.all(context[:-1] < context[1:])
        localcore = np.searchsorted(context, core).astype(np.int32)
        np.testing.assert_array_equal(context[localcore], core)
        localgraph = graph if case == 'fullcontext16' else graph[context][:, context].tocsr()
        # Retain parent affinity weights exactly; do not renormalize a cropped graph.
        assert localgraph.data.max() == maximum_weight
        witness_rows = np.linspace(0, len(core)-1, 64, dtype=int)
        for k in witness_rows:
            original = graph.getrow(int(core[k])); actual = localgraph.getrow(int(localcore[k]))
            translated = context[actual.indices]
            at = np.searchsorted(original.indices, translated)
            np.testing.assert_array_equal(original.indices[at], translated)
            np.testing.assert_array_equal(original.data[at], actual.data)
        mass = float(graph[core].sum(dtype=np.float64)); retained = float(localgraph[localcore].sum(dtype=np.float64))
        total_mass += mass; retained_mass += retained
        seed = 2026101956+d*100000+j*1000
        points, record = continue_core(parent[context], localgraph, localcore, 100, seed, check,
            negative_range=len(context), negative_scale=1., adaptation_samples=0)
        assert record['context_outside_core_fixed_exactly'] and record['core_row_epochs'] == 100*len(core)
        assembled[core] = points; seen[core] += 1; np.save(folder/f'core{j:02d}.f32.npy', points)
        record.update(core=j, seed=seed, retained_directed_affinity_fraction=retained/mass,
                      context_indices_sha256=None if case == 'fullcontext16' else sha(halo_root/f'{case}-child{j:02d}.u32.npy'),
                      parent_affinities_unrenormalized=True, input_context='same fixed full-range parent100 for every core')
        records.append(record)
        write(folder/'progress.json', {'status': 'fitting_equal_update_halo_cores', 'utc': now(), 'completed_cores': j+1,
              'total_cores': 16, 'seconds': time.monotonic()-started})
    assert np.all(seen == 1) and sum(r['core_row_epochs'] for r in records) == 100*n
    retention = retained_mass/total_mass
    if case == 'fullcontext16': assert abs(retention-1) < 1e-14
    else: assert abs(retention-hr['training_fuzzy_affinity_retention'][case]) < 1e-12
    np.save(folder/'local.f32.npy', assembled); np.save(folder/'aligned.f64.npy', align(assembled, transform))
    result = {'status': 'complete', 'utc': now(), 'dimension': d, 'window': 0, 'case': case,
              'seconds': time.monotonic()-started, 'parent_rows': n, 'alignment': transform, 'cores': records,
              'core_rows_updated_once': n, 'total_row_epochs_with_parent': 200*n,
              'training_affinity_retained': retention, 'all_context_fixed_outside_core': True,
              'single_parent_similarity_no_child_realignments': True, 'fullparent_receipt_sha256': sha(parent_root/'complete.json'),
              'halo_receipt_sha256': sha(halo_root/'complete.json'), 'source_graph_receipt_sha256': sha(GRAPH/key/'complete.json'),
              'files': {p.name: sha(p) for p in folder.glob('*.npy')}, 'candidate_quality_computed': False,
              'query_features_used_for_fit': False, 'confirmation_quality_opened': False}
    write(folder/'complete.json', result); return result


def run():
    started = time.monotonic(); plan = read(H/'monet-halo-fit-intent-v1.json'); write(OUT/'contract.json', plan)
    for path, digest in plan['input_sha256'].items(): checked(path, digest)
    for name, digest in read(VENDOR/'manifest.json').items(): checked(VENDOR/name, digest)
    assert read(HALO/'summary.json')['training_gate_both_dimensions']
    records = []
    with ProcessPoolExecutor(max_workers=2, mp_context=mp.get_context('spawn')) as pool:
        futures = [pool.submit(fit, (d, case)) for d in [2, 3] for case in CASES]
        for future in as_completed(futures):
            records.append(future.result()); write(OUT/'progress.json', {'status': 'fitting_halo_context_ablation',
                'utc': now(), 'completed_cases': len(records), 'total_cases': 6})
    write(OUT/'summary.json', {'status': 'complete', 'utc': now(), 'seconds': time.monotonic()-started,
          'regions': records, 'candidate_quality_computed': False, 'production_promotion': False,
          'scope': 'Two fixed1M w0 regional mechanism pilots. All16 balanced cores update100epochs against fixed context, preserving parent weights. Geometry/source halos200K and full1M context; identical per-core seeds, full-context negative sampling with unit strength, no adaptive factor. Parent100+100N core updates equals200N for each arm. No embeddings reloaded; no query fitting.'})


if __name__ == '__main__': run()
