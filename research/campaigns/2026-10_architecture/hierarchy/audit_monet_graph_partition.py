"""Independent upper-triangle cuts, quantization and public partition replay."""
import sys
import time
import numba
import numpy as np
from scipy import sparse
from threadpoolctl import threadpool_limits
from hierarchy_common import H, read, write, now, sha
import audit_comparisons as audit
from monet_graph_partition import inputs, PACKAGE, PACKAGE_MANIFEST
from umap_frozen_transform import VENDOR

sys.path.insert(0, str(PACKAGE))
import pymetis

OUT = H/'monet-graph-partition-audit-v2'
STUDY = H/'monet-graph-partition-v2'


def quantize(values):
    scaled = values.astype(np.longdouble)*10000.
    lower = np.floor(scaled); fraction = scaled-lower
    return (lower+((fraction > .5) | ((fraction == .5) & (lower % 2 == 1)))).astype(np.int64)


def run():
    started = time.monotonic(); plan = read(H/'monet-graph-partition-audit-intent-v2.json'); write(OUT/'contract.json', plan)
    for p, d in plan['input_sha256'].items(): audit.bind(p, d)
    while not (STUDY/'terminal.json').exists(): audit.check(); time.sleep(5)
    summary = audit.terminal(STUDY); intent = read(H/'monet-graph-partition-intent-v2.json')
    for p, d in intent['input_sha256'].items(): audit.bind(p, d)
    package = read(PACKAGE_MANIFEST); audit.bind(PACKAGE_MANIFEST)
    for name, digest in package['files'].items(): audit.bind(PACKAGE/name, digest)
    for name, digest in read(VENDOR/'manifest.json').items(): audit.bind(VENDOR/name, digest)
    records = []; maximum_fraction_error = 0.
    for d in [2, 3]:
        for w in [0, 4, 8, 12]:
            key, graphroot, fitroot, gr, fr, nn, g, old = inputs(d, w)
            folder = STUDY/key; record = audit.receipt(folder)
            assert record == next(r for r in summary['regions'] if r['dimension'] == d and r['window'] == w)
            audit.bind(graphroot/'complete.json', record['graph_receipt_sha256'])
            audit.bind(fitroot/'complete.json', record['fit_receipt_sha256'])
            audit.bind(fitroot/'complete-owner.i8.npy', record['original_owner_sha256'])
            owner = np.load(folder/'source-owner.i8.npy'); targets = np.load(folder/'targets.f64.npy')
            assert set(np.unique(owner)) == {0, 1, 2, 3} and len(owner) == 1000000
            counts = np.bincount(old, minlength=4); actual = np.bincount(owner, minlength=4)
            np.testing.assert_array_equal(counts, record['geometry_counts']); np.testing.assert_array_equal(actual, record['source_graph_counts'])
            expected = counts.astype(np.float64)/len(owner); expected[3] = 1.-sum(float(v) for v in expected[:3])
            np.testing.assert_array_equal(expected, targets)
            size_change = max(abs(int(a)-int(c))/int(c) for a, c in zip(actual, counts))
            audit.close(size_change, record['maximum_absolute_relative_size_change'])
            transpose = g.T.tocsr(); transpose.sort_indices()
            np.testing.assert_array_equal(g.indptr, transpose.indptr)
            np.testing.assert_array_equal(g.indices, transpose.indices)
            asymmetry = float(np.max(abs(g.data.astype(np.float64)-transpose.data)))
            assert asymmetry <= np.finfo(np.float32).eps and asymmetry == record['maximum_float_pair_asymmetry']
            assert record['partition_pair_mean_only_optimizer_affinities_unchanged']
            pair_mean = (g.data.astype(np.longdouble)+transpose.data.astype(np.longdouble))/2
            weights = quantize(pair_mean); assert weights.min() > 0
            from monet_scale_graphs import array_sha
            for name, a in [('indptr', g.indptr), ('indices', g.indices), ('data', g.data)]: assert array_sha(a) == record['float_graph_array_sha256'][name]
            assert array_sha(weights) == record['quantized_weights_sha256']
            seed = 2026102001+100*d+w; assert seed == record['partition_seed']
            options = pymetis.Options(seed=seed, ufactor=10, ncuts=1, niter=10, objtype=pymetis.ObjType.CUT, contig=0)
            repeat = pymetis.part_graph(4, adjacency=pymetis.CSRAdjacency(np.array(g.indptr, np.int64), np.array(g.indices, np.int64)),
                                       eweights=weights, tpwgts=expected.tolist(), recursive=False, options=options)
            np.testing.assert_array_equal(owner, repeat.vertex_part)
            # A paired mean counts the original directed float mass once per
            # undirected edge. Do not assume its two FP32 values are identical.
            symmetric = sparse.csr_matrix((pair_mean, g.indices, g.indptr), shape=g.shape)
            upper = sparse.triu(symmetric, 1, format='coo'); assert 2*upper.nnz == g.nnz
            total = np.sum(upper.data.astype(np.longdouble), dtype=np.longdouble); upper_weights = quantize(upper.data)
            outcomes = {}
            for name, labels in [('geometry', old), ('source_graph', owner)]:
                cross = labels[upper.row] != labels[upper.col]
                mass = np.sum(upper.data[cross].astype(np.longdouble), dtype=np.longdouble)
                fraction = float(mass/total); integer = int(upper_weights[cross].sum(dtype=np.int64)); saved = record[name]
                audit.close(fraction, saved['weighted_cut_fraction'])
                maximum_fraction_error = max(maximum_fraction_error, abs(fraction-saved['weighted_cut_fraction']))
                assert integer == saved['integer_weighted_undirected_cut'] and int(cross.sum()) == saved['undirected_cut_edges']
                np.testing.assert_allclose([float(2*mass), float(2*total)], [saved['weighted_cut_sum_both_directions'], saved['total_weight_both_directions']], rtol=2e-14, atol=1e-10)
                directed = sum(int(np.count_nonzero(labels[nn[:, j]] != labels)) for j in range(1, 15))/(14*len(owner))
                audit.close(directed, saved['directed_source14_cross_fraction']); outcomes[name] = fraction
            assert int(repeat.edge_cuts) == record['source_graph']['integer_weighted_undirected_cut']
            records.append({'dimension': d, 'window': w, **outcomes, 'size_change': size_change})
            write(OUT/'progress.json', {'status': 'independent_source_partition_audit', 'utc': now(), 'completed_regions': len(records), 'total_regions': 8})
    overall = 1-sum(r['source_graph'] for r in records)/sum(r['geometry'] for r in records)
    by_dimension = {str(d): 1-sum(r['source_graph'] for r in records if r['dimension'] == d)/sum(r['geometry'] for r in records if r['dimension'] == d) for d in [2, 3]}
    improving = sum(r['source_graph'] < r['geometry'] for r in records); balanced = all(r['size_change'] <= .02 for r in records)
    gate = bool(balanced and overall >= .10 and min(by_dimension.values()) >= .05 and improving >= 6)
    audit.close(overall, summary['relative_mean_weighted_cut_reduction'])
    for d in ['2', '3']: audit.close(by_dimension[d], summary['relative_cut_reduction_by_dimension'][d])
    assert improving == summary['regions_with_strictly_less_cut'] and balanced == summary['all_eight_size_matching_passed']
    assert gate == summary['fit_admitted'] and not summary['new_map_quality_opened'] and not summary['confirmation_opened']
    write(OUT/'bindings.json', audit.BINDINGS)
    write(OUT/'summary.json', {'status': 'complete', 'utc': now(), 'seconds_including_queue': time.monotonic()-started,
          'all_eight_public_partitions_reproduced_exactly': True, 'all_eight_weight_quantizations_and_graph_hashes_reproduced': True,
          'independent_upper_triangle_cuts_and_directed14_counts_passed': True, 'maximum_cut_fraction_difference': maximum_fraction_error,
          'all_training_admission_gates_reproduced': True, 'fit_admitted': gate, 'bound_artifacts': len(audit.BINDINGS),
          'bindings_sha256': sha(OUT/'bindings.json'), 'new_map_quality_opened': False, 'confirmation_opened': False,
          'scope': 'Source-graph construction shares the already-qualified frozen fuzzy-graph builder. Independent longdouble paired-direction mean/triangle-count/cut/round-to-even quantization checks and publicMETIS replays verify the partition and gate, not new embedding quality. Optimizer retains original directedFP32affinities.'})


if __name__ == '__main__':
    numba.set_num_threads(1)
    with threadpool_limits(limits=2): run()
