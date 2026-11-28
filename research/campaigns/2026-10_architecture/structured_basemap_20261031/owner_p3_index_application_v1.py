"""Saved P3 global3D indexes, complete payload timing and information scope."""
from pathlib import Path
import gc
import hashlib
import json
import os
import pickle
import resource
import struct
import sys
import time
import traceback
import numpy as np
from scipy.spatial import cKDTree
from threadpoolctl import threadpool_limits
from .durable_common import bind, checked, read, write
from .owner_r4_profiles_v1 import unbundle
from .owner_r4_truth_v1 import bundle
from .architecture_rank_v1 import _expanded_radius


ROW = np.dtype([('stable_id', '<u8'), ('coordinate', '<f4', (3,))], align=False)
MAGIC = b'BMAPG3D1'


def array(binding, mmap=None):
    return np.load(checked(binding), mmap_mode=mmap, allow_pickle=False)


def rss():
    return int(Path('/proc/self/statm').read_text().split()[1]) * os.sysconf('SC_PAGE_SIZE')


def inventory(bindings):
    paths, contents = {}, {}
    for binding in bindings:
        path = Path(checked(binding))
        record = dict(binding=bind(path), bytes=path.stat().st_size)
        paths[str(path)] = record
        contents.setdefault(record['binding']['sha256'], record)
    return dict(files=paths, distinct_path_bytes=sum(v['bytes'] for v in paths.values()),
                unique_content_bytes=sum(v['bytes'] for v in contents.values()))


def encode(metadata, ids, coordinates):
    if coordinates.shape != (len(ids), 3) or np.any(ids < 0) or not np.isfinite(coordinates).all():
        raise ValueError('Finite global3D coordinates and nonnegative IDs required')
    header = json.dumps(dict(metadata, schema='persistent-global3D-v1', view='global',
        rows=len(ids), row_bytes=ROW.itemsize, fields=['stable_id:u64', 'coordinate:3xf32']),
        sort_keys=True, separators=(',', ':')).encode()
    rows = np.empty(len(ids), ROW)
    rows['stable_id'], rows['coordinate'] = ids, coordinates
    return MAGIC + struct.pack('<I', len(header)) + header + rows.tobytes()


def decode(blob):
    if blob[:8] != MAGIC:
        raise ValueError('Unknown global3D payload')
    size = struct.unpack('<I', blob[8:12])[0]
    header = json.loads(blob[12:12 + size])
    if len(blob) != 12 + size + header['rows'] * ROW.itemsize:
        raise ValueError('Truncated global3D payload')
    return header, np.frombuffer(blob, ROW, offset=12 + size, count=header['rows'])


def information(spec, source):
    direct = array(source['roles']['ids'])
    ordered = np.sort(direct)
    if len(ordered) != 1000000 or np.any(ordered[1:] == ordered[:-1]):
        raise ValueError('Exact unique original1M fitting support required')
    pool, prototypes = [array(source['source'][key]) for key in ('candidate_ids', 'prototype_ids')]
    if not np.array_equal(pool, direct[:16384]):
        raise ValueError('Prototype/temperature candidate support changed')
    positions = np.searchsorted(ordered, prototypes)
    if np.any(positions == len(ordered)) or not np.array_equal(ordered[positions], prototypes):
        raise ValueError('Source prototypes are not the original fitting subset')
    roles = read(checked(source['source_identity']['roles']))
    manifest = read(checked(source['source_identity']['source_manifest']))
    pca = spec.get('inherited_PCA')
    if pca:
        audit = read(checked(pca['identity_audit']))
        if (audit['status'] != 'verified' or audit['fit_rows'] != 6000000
                or not audit['fit_ids_equal_nested_6m_membership']
                or 'inheritedprotectedclosurealreadyremoved' not in roles['role_identity_checks']):
            raise ValueError('Original disjoint PCA information audit required')
        checked(pca['model'])
    return dict(direct_training_ids=source['roles']['ids'], direct_training_rows=1000000,
        source_graph=source['original_graph'], graph_support_rows=1000000,
        candidate_ids=source['source']['candidate_ids'], candidate_rows=16384,
        prototype_ids=source['source']['prototype_ids'], prototype_rows=128,
        temperature_fit_rows=1024, prototype_and_temperature_subsets_verified=True,
        known_fitting_role_union_rows=7000000 if pca else 1000000,
        inherited_PCA=pca, role_disjointness_evidence=source['source_identity']['roles'],
        source_manifest=source['source_identity']['source_manifest'], source_provenance=manifest['source'],
        upstream_encoder_training_identity_overlap='unknown',
        inherited_basemap_weights=False, teacher_labels=False,
        canonical_input_cache_reuse=source['source_cache_result'],
        scope='Fresh P3 parameters use1M training identities and their original graph; source prototypes and temperatures are subsets. Reusing canonical embeddings from R4 does not inherit its learned4M basemap. MONET additionally inherits the audited disjoint6M PCA fit; no protected arrays were opened. Development/calibration and reference identities are evaluation/search roles, not fitted information. Encoder pretraining and historical PCA producer cost are unknown, not zero.')


def run(spec, out):
    ranks = read(checked(spec['rank_result']))['result']
    source = read(checked(spec['source_result']))['result']
    data = read(checked(spec['evaluation_source']))['result']
    served = read(checked(spec['serving_result']))['result']
    qi, qf = [array(data['roles']['dev'][k]) for k in ('ids', 'families')]
    ri, rf = [array(data['roles']['reference'][k]) for k in ('ids', 'families')]
    if len(qi) != 4096 or len(ri) != 1000000:
        raise ValueError('Original complete clean1M reference and4096-query role required')
    n = 64 if spec.get('cost_only') else 4096
    primary = {k: v for k, v in ranks['profiles'].items() if v['definition']['quality'] == 'primary'}
    if len(primary) != 4 or any(v['definition']['dimension'] != 3 for v in primary.values()):
        raise ValueError('Both original arms and half/final displayed profiles required')
    family_ids, family_count = np.unique(rf, return_counts=True)
    family_counts = dict(zip(family_ids.tolist(), family_count.tolist()))
    info = information(spec, source)
    cases = {}
    union_bindings = []
    for name, entry in sorted(primary.items()):
        started_cpu = time.process_time()
        expected = unbundle(entry['profile'])
        if not np.array_equal(expected['query_ids'], qi) or not np.array_equal(expected['query_families'], qf):
            raise ValueError('Exact scored query ordering required')
        if entry['columns'] != [32, 35]:
            raise ValueError('Global displayed3D columns required')
        query = array(entry['query_state'])[:, 32:35].copy()
        original_reference = array(entry['reference_state'], 'r')
        reference_path = out/'retained'/(name+'-reference3D.npy')
        with reference_path.open('xb') as handle:
            np.save(handle, np.array(original_reference[:, 32:35], copy=True), allow_pickle=False)
        original_reference._mmap.close()
        reference_binding = bind(reference_path)
        reference = array(reference_binding)
        before_rss = rss()
        began = time.monotonic()
        tree = cKDTree(reference.astype(np.float64), leafsize=16, copy_data=True,
                       balanced_tree=True, compact_nodes=True)
        build_seconds = time.monotonic()-began
        index_path = out/'scratch'/(name+'-index.pkl')
        began = time.monotonic()
        with index_path.open('xb') as handle:
            pickle.dump(tree, handle, protocol=5)
        serialization_seconds = time.monotonic()-began
        index_binding = bind(index_path)
        index_bytes = index_path.stat().st_size
        del tree
        gc.collect()
        began = time.monotonic()
        with index_path.open('rb') as handle:
            tree = pickle.load(handle)
        reload_seconds = time.monotonic()-began
        loaded_rss = rss()
        model_key = entry['definition']['arm']+'-u'+str(entry['definition']['checkpoint'])
        model = served['models'][model_key]['deployment']
        dependencies = [model, data['roles']['reference']['ids'], data['roles']['reference']['families'],
                        reference_binding] + list(spec['placement_sources'].values())
        files = inventory(dependencies)
        union_bindings.extend(dependencies)
        query_cost_started = time.process_time()
        search, encoding, decoding = [np.zeros((n, 6)) for _ in range(3)]
        returned, sizes, boundary = [np.zeros((n, 6), np.int64) for _ in range(3)]
        top15 = np.full((n, 15), -1, np.int64)
        eligible = np.empty(n, np.int64)
        stream = hashlib.sha256()
        examples = {}
        for row in range(n):
            excluded = family_counts.get(int(qf[row]), 0)
            eligible[row] = len(ri)-excluded
            point = query[row].astype(np.float64)
            for col, budget in enumerate(expected['requested_budget'][row]):
                begun = time.monotonic()
                count = min(int(budget), int(eligible[row]))
                distance, _ = tree.query(point, k=min(count+excluded, len(ri)), workers=1)
                positions = np.asarray(tree.query_ball_point(point,
                    _expanded_radius(float(np.atleast_1d(distance)[-1]), 3), workers=1), np.int64)
                positions = positions[(ri[positions] != qi[row]) & (rf[positions] != qf[row])]
                delta = tree.data[positions]-point
                squared = delta[:, 0]*delta[:, 0]
                for axis in (1, 2):
                    squared = squared+delta[:, axis]*delta[:, axis]
                order = np.lexsort((ri[positions], squared))
                if len(order) < count:
                    raise AssertionError('Index omitted eligible rows')
                chosen = positions[order[:count]]
                boundary[row, col] = int((squared <= squared[order[count-1]]).sum())
                ids, coordinates = ri[chosen], reference[chosen]
                returned[row, col] = count
                if col == 0:
                    top15[row, :count] = ids
                search[row, col] = time.monotonic()-begun
                begun = time.monotonic()
                blob = encode(dict(model=model['sha256'], reference=reference_binding['sha256'],
                    frame=name, query_stable_id=int(qi[row]), requested_budget=int(budget)), ids, coordinates)
                encoding[row, col] = time.monotonic()-begun
                begun = time.monotonic()
                header, decoded = decode(blob)
                decoding[row, col] = time.monotonic()-begun
                if not np.array_equal(decoded['stable_id'], ids) or not np.array_equal(decoded['coordinate'].view(np.uint32), coordinates.view(np.uint32)):
                    raise AssertionError('Serialized global3D output differs')
                sizes[row, col] = len(blob)
                stream.update(blob)
                if row == 0:
                    path = out/'retained'/(name+'-B'+str(int(budget))+'.bin')
                    path.write_bytes(blob)
                    examples[str(int(budget))] = bind(path)
        query_cpu = time.process_time()-query_cost_started
        if (not np.array_equal(top15, expected['map_top15_reference_ids'][:n])
                or not np.array_equal(eligible, expected['eligible_reference_count'][:n])
                or not np.array_equal(returned, expected['actual_budget'][:n])):
            raise AssertionError('Saved profile/top15/payload/budget identity differs')
        path = out/'retained'/(name+'-measurements.json')
        write(path, bundle(path.with_suffix('.npz'), dict(search_seconds=search, encode_seconds=encoding,
            decode_seconds=decoding, returned_rows=returned, payload_bytes=sizes, boundary_rows=boundary,
            eligible_reference_count=eligible, top15_ids=top15, query_ids=qi[:n])))
        fixed_cpu = time.process_time()-started_cpu-query_cpu
        cases[name] = dict(definition=entry['definition'], profile=entry['profile'], measurements=bind(path),
            queries=n, references=len(ri), all_six_budgets=True, exact_top15_eligibility_budget=True,
            all_payloads_roundtripped=True, payload_stream_sha256=stream.hexdigest(), examples=examples,
            build_seconds=build_seconds, serialization_seconds=serialization_seconds, reload_seconds=reload_seconds,
            serialized_index=dict(binding=index_binding, bytes=index_bytes), index_retired_after_measurement=True,
            reference_cache=reference_binding, model=model, canonical_placement_and_search_files=files,
            served_file_union_plus_index_bytes=files['unique_content_bytes']+index_bytes,
            optional_precanonical_PCA_file=None if not spec.get('inherited_PCA') else spec['inherited_PCA']['model'],
            measured_query_loop_CPU_seconds=query_cpu, measured_fixed_CPU_seconds=fixed_cpu,
            source_worker_baseline_RSS_bytes=before_rss, index_loaded_worker_RSS_bytes=loaded_rss,
            cumulative_worker_peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
            latency_quantiles={key: {str(q): np.quantile(a, q, axis=0, method='linear').tolist() for q in (.5, .95, .99)}
                for key, a in [('search', search), ('encode', encoding), ('decode', decoding)]},
            payload_bytes_mean=sizes.mean(0).tolist(), payload_row_bytes=ROW.itemsize)
        index_path.unlink()
        del tree, reference, expected
        gc.collect()
        write(out/'progress.json', dict(complete_cases=list(cases)))
    return dict(dataset=source['dataset'], cost_only=bool(spec.get('cost_only')), cases=cases,
        known_information=info, all_products_existing_file_union=inventory(union_bindings),
        reference_identity=data['roles']['reference'], original_serving=spec['serving_result'],
        source_preparation_timing=source['timing'], source_preparation_result=spec['source_result'],
        scope='All four original displayed3D half/final L/S products, full1M references, six independent exact boundary/stable-ID searches. Cost mode uses first64 fixed queries; production uses all4096. Global3D payload contains IDs and full3D coordinates in one fixed frame. Search includes family exclusion and returned gathers; encode/decode separate; receipt includes validation/hashing. Actual compact3D reference files are retained and loaded, and their bytes are counted. Index contains FP64 coordinates and is retired after its serialized bytes/hash and reload measurement. Placement uses the qualified canonical768 boundary and no corpus lookup; the reference index is application search state. Model includes frozen source prototypes/temperatures. Research35D projections/optimizer/distance caches are not required by this measured serving variant. PCA is disclosed separately before the canonical boundary; no new raw-input latency measurement. No disk-cold, browser/network or encoder claim; OS cache uncontrolled. New CPU charged once; inherited producer costs not recharged.')


def main(path):
    spec = read(path)
    out = Path(spec['output'])
    (out/'retained').mkdir(parents=True, exist_ok=True)
    (out/'scratch').mkdir(exist_ok=True)
    started = time.monotonic()
    guard = threadpool_limits(1)
    try:
        write(out/'result.json', dict(status='complete', result=run(spec, out), elapsed_seconds=time.monotonic()-started))
    except BaseException as exc:
        write(out/'result.json', dict(status='failed', error=str(exc), traceback=traceback.format_exc(),
            scientific_rejection=False, elapsed_seconds=time.monotonic()-started))
        raise


if __name__ == '__main__':
    main(sys.argv[1])
