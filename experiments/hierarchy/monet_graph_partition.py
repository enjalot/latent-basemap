"""Training-only, size-matched source-graph cores; no new map quality."""
import gc
import sys
import time
import numba
import numpy as np
from threadpoolctl import threadpool_limits
from hierarchy_common import H, checked, now, read, sha, write
from monet_followup_common import check, WINDOWS
from monet_zoom_scores import bound_record
from monet_pinned_core import fuzzy_graph
from monet_scale_graphs import array_sha
from umap_frozen_transform import VENDOR

PACKAGE = H/'runtime-deps/pymetis-2025.2.2'
PACKAGE_MANIFEST = H/'runtime-deps/pymetis-2025.2.2-manifest.json'
sys.path.insert(0, str(PACKAGE))
import pymetis

OUT = H/'monet-graph-partition-v2'


def validate_package():
    record = read(PACKAGE_MANIFEST)
    assert record['pymetis_version'] == pymetis.version == '2025.2.2'
    assert str(pymetis.zero_copy_dtype()) == 'int64'
    for name, digest in record['files'].items(): checked(PACKAGE/name, digest)
    return record


def inputs(d, w):
    key = f'{d}d-w{w:02d}'; graph = H/'monet-scale-graphs1m-v1'/key; fit = H/'monet-scale-fits1m-v1'/key
    gr = bound_record(graph); fr = bound_record(fit)
    assert gr['graph_gate_passed'] and gr['training_admitted']
    checked(graph/'complete.json', fr['graph_receipt_sha256'])
    nn = np.load(graph/'neighbors-with-self.i32.npy')[:, :15].copy()
    distances = np.load(graph/'cosdist-with-self.f32.npy')[:, :15].copy()
    g, _, _ = fuzzy_graph(nn, distances, fr['fit_seed'])
    g.data[g.data < g.data.max()/100.] = 0; g.eliminate_zeros(); g.sort_indices()
    assert not np.any(g.diagonal())
    # The frozen fuzzy union evaluates a+(b-a*b). Its reverse direction
    # evaluates b+(a-a*b), so FP32 weights need not be bitwise symmetric.
    # Require identical sparsity and at most one FP32 epsilon disagreement;
    # the optimizer still receives these exact original directed weights.
    symmetric_values(g)
    assert np.isfinite(g.data).all() and g.data.min() > 0
    assert g.nnz == fr['cases']['block_full_unit']['cores'][0]['parent_directed_edges']
    original = np.load(fit/'complete-owner.i8.npy')
    assert g.shape == (1000000, 1000000) and original.shape == (1000000,)
    assert set(np.unique(original)) == {0, 1, 2, 3}
    return key, graph, fit, gr, fr, nn, g, original


def symmetric_values(g):
    reverse = g.T.tocsr(); reverse.sort_indices()
    np.testing.assert_array_equal(g.indptr, reverse.indptr)
    np.testing.assert_array_equal(g.indices, reverse.indices)
    assert np.max(abs(g.data.astype(np.float64)-reverse.data)) <= np.finfo(np.float32).eps
    return (g.data.astype(np.float64)+reverse.data.astype(np.float64))*.5


def quantified(g):
    # METIS requires exactly symmetric integer edges. Mean the pair at FP64
    # before rounding; this representation is used only by the partitioner.
    return np.rint(symmetric_values(g)*10000.).astype(np.int64)


def partition(g, target_counts, seed):
    weights = quantified(g); assert weights.min() > 0
    targets = target_counts.astype(np.float64)/g.shape[0]
    # Enforce a unit sum in the public interface without changing requested sizes.
    targets[-1] = 1.-sum(float(x) for x in targets[:-1])
    adjacency = pymetis.CSRAdjacency(g.indptr.astype(np.int64), g.indices.astype(np.int64))
    options = pymetis.Options(seed=seed, ufactor=10, ncuts=1, niter=10, objtype=pymetis.ObjType.CUT, contig=0)
    result = pymetis.part_graph(4, adjacency=adjacency, eweights=weights, tpwgts=targets.tolist(), recursive=False, options=options)
    return np.array(result.vertex_part, np.int8), int(result.edge_cuts), weights, targets


def cuts(g, owner, integer_weights, neighbors=None):
    weighted = total = 0.; integer = 0; count = 0
    for begin in range(0, g.shape[0], 65536):
        check(); end = min(g.shape[0], begin+65536); lo, hi = g.indptr[begin], g.indptr[end]
        row = np.repeat(np.arange(begin, end), np.diff(g.indptr[begin:end+1]))
        cross = owner[row] != owner[g.indices[lo:hi]]; values = g.data[lo:hi].astype(np.float64)
        weighted += float(values[cross].sum()); total += float(values.sum())
        integer += int(integer_weights[lo:hi][cross].sum(dtype=np.int64)); count += int(cross.sum())
    assert integer % 2 == count % 2 == 0
    result = {'weighted_cut_fraction': weighted/total, 'weighted_cut_sum_both_directions': weighted,
              'total_weight_both_directions': total, 'integer_weighted_undirected_cut': integer//2,
              'undirected_cut_edges': count//2, 'pruned_directed_edges': int(g.nnz)}
    if neighbors is not None:
        result['directed_source14_cross_fraction'] = float(np.mean(owner[neighbors[:, 1:15]] != owner[:, None]))
    return result


def admission(records):
    old = np.array([r['geometry']['weighted_cut_fraction'] for r in records])
    new = np.array([r['source_graph']['weighted_cut_fraction'] for r in records])
    relative = 1-new.mean()/old.mean()
    by_dimension = {str(d): 1-np.mean([r['source_graph']['weighted_cut_fraction'] for r in records if r['dimension'] == d])/
                                 np.mean([r['geometry']['weighted_cut_fraction'] for r in records if r['dimension'] == d]) for d in [2, 3]}
    balance = all(r['maximum_absolute_relative_size_change'] <= .02 for r in records)
    passing = bool(balance and relative >= .10 and min(by_dimension.values()) >= .05 and int((new < old).sum()) >= 6)
    return {'fit_admitted': passing, 'all_eight_size_matching_passed': balance,
            'relative_mean_weighted_cut_reduction': float(relative), 'relative_cut_reduction_by_dimension': by_dimension,
            'regions_with_strictly_less_cut': int((new < old).sum()), 'required_relative_mean_reduction': .10,
            'required_each_dimension_relative_reduction': .05, 'required_improving_regions': 6,
            'maximum_relative_size_change_allowed': .02}


def run():
    started = time.monotonic(); plan = read(H/'monet-graph-partition-intent-v2.json'); write(OUT/'contract.json', plan)
    for path, digest in plan['input_sha256'].items(): check(); checked(path, digest)
    validate_package()
    for name, digest in read(VENDOR/'manifest.json').items(): checked(VENDOR/name, digest)
    records = []
    for d in [2, 3]:
        for w in WINDOWS:
            tick = time.monotonic(); key, graph, fit, gr, fr, nn, g, old = inputs(d, w)
            folder = OUT/key; folder.mkdir(); counts = np.bincount(old, minlength=4)
            seed = 2026102001+d*100+w; runstart = time.monotonic()
            owner, edgecut, weights, targets = partition(g, counts, seed); partition_seconds = time.monotonic()-runstart
            assert owner.shape == old.shape and set(np.unique(owner)) == {0, 1, 2, 3}
            actual = np.bincount(owner, minlength=4); assert actual.min() > 1024
            control = cuts(g, old, weights, nn); changed = cuts(g, owner, weights, nn)
            assert changed['integer_weighted_undirected_cut'] == edgecut
            np.save(folder/'source-owner.i8.npy', owner); np.save(folder/'targets.f64.npy', targets)
            record = {'status': 'complete', 'utc': now(), 'dimension': d, 'window': w, 'rows': len(owner),
                      'seconds': time.monotonic()-tick, 'partition_seconds': partition_seconds, 'partition_seed': seed,
                      'geometry_counts': counts.tolist(), 'source_graph_counts': actual.tolist(),
                      'maximum_absolute_relative_size_change': float(np.max(abs(actual-counts)/counts)),
                      'geometry': control, 'source_graph': changed, 'public_metis_objective_equals_independent_cut': True,
                      'graph_receipt_sha256': sha(graph/'complete.json'), 'fit_receipt_sha256': sha(fit/'complete.json'),
                      'float_graph_array_sha256': {name: array_sha(a) for name, a in [('indptr', g.indptr), ('indices', g.indices), ('data', g.data)]},
                      'quantized_weights_sha256': array_sha(weights), 'original_owner_sha256': sha(fit/'complete-owner.i8.npy'),
                      'maximum_float_pair_asymmetry': float(abs((g-g.T).data).max()) if (g-g.T).nnz else 0.,
                      'partition_pair_mean_only_optimizer_affinities_unchanged': True,
                      'files': {p.name: sha(p) for p in folder.glob('*.npy')}, 'new_map_quality_opened': False}
            write(folder/'complete.json', record); records.append(record)
            write(OUT/'progress.json', {'status': 'training_graph_core_partition', 'utc': now(), 'completed_regions': len(records), 'total_regions': 8})
            del nn, g, old, owner, weights; gc.collect()
    gate = admission(records)
    write(OUT/'summary.json', {'status': 'complete', 'utc': now(), 'seconds': time.monotonic()-started,
          'regions': records, **gate, 'new_map_quality_opened': False, 'confirmation_opened': False,
          'scope': 'Eight existing qualified1Msourcegraphs; effective100-epoch fuzzy edges, symmetric sparsity andself-free, pairweight disagreement<=FP32eps. METISonly: FP64meanofeachdirection thenintegerquantization; originaldirectedFP32affinities unchangedforanylaterfit andfloatcutmetrics. Targets match oldgeometric-corecounts within2%relative. Onefixedpartitionseed/region, no selection amongruns. Training-onlycut/admission, notmapfidelity orHSNE/HUMAP reproduction. Independentpartitionauditrequiredbeforefit.'})


if __name__ == '__main__':
    numba.set_num_threads(1)
    with threadpool_limits(limits=1): run()
