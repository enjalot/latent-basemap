"""Original four-prefix 3D indexes, six-budget payloads and dependency unions."""
from pathlib import Path
import gc
import hashlib
import json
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
from .owner_p1r3_fit_v1 import resolve_producers
from .owner_p1_profiles_v1 import unbundle
from .owner_r4_truth_v1 import bundle
from .owner_m2_payload_cost_v1 import groups
from .architecture_rank_v1 import _expanded_radius
from .owner_r4_payload_v1 import rss_bytes
from .owner_p1r3_profiles_v1 import distribution


ROW = np.dtype([('stable_id', '<u8'), ('overview', '<f4', (3,)),
                ('detail', '<f4', (3,)), ('prefix', '<i2')], align=False)
MAGIC = b'BMAP3D1\x00'


def payload(metadata, ids, overview, detail, prefix):
    if overview.shape != (len(ids), 3) or detail.shape != overview.shape:
        raise ValueError('Full3D overview and detail required')
    if np.any(ids < 0) or not np.isfinite(overview).all() or not np.isfinite(detail).all():
        raise ValueError('Finite actual coordinates and nonnegative stable IDs required')
    header = json.dumps(dict(metadata, schema='basemap-named-3d-prefix-v1', rows=len(ids),
        row_bytes=ROW.itemsize, fields=['stable_id:u64', 'overview:3xf32', 'detail:3xf32', 'prefix:i16'],
        overview_frame='inherited-root3D', detail_frame='named-prefix3D'), sort_keys=True, separators=(',', ':')).encode()
    rows = np.empty(len(ids), ROW)
    rows['stable_id'], rows['overview'], rows['detail'], rows['prefix'] = ids, overview, detail, prefix
    return MAGIC + struct.pack('<I', len(header)) + header + rows.tobytes()


def decoded(blob):
    if blob[:8] != MAGIC:
        raise ValueError('Unknown3D payload')
    size = struct.unpack('<I', blob[8:12])[0]
    header = json.loads(blob[12:12 + size])
    if len(blob) != 12 + size + header['rows'] * ROW.itemsize:
        raise ValueError('Truncated3D payload')
    return header, np.frombuffer(blob, ROW, offset=12 + size, count=header['rows'])


def array(binding):
    return np.load(checked(binding), allow_pickle=False)


def run(spec, out):
    science = read(checked(spec['scientific']))
    base = read(checked(spec['base_result']))['result']
    routes = read(checked(spec['route_result']))['result']['arms'][spec['arm']]
    head = read(checked(spec['head_result']))['result']
    if not head.get('endpoints'):
        return dict(status='undefined_original_head_prerequisite', reason=head, scientific_rejection=False)
    profiles = read(checked(spec['profiles_result']))['result']['profiles']
    serving = read(checked(spec['serving_result']))['result']
    cases, indexes, releases, unique_files = {}, {}, {}, {}
    for endpoint in ('40960', '81920'):
        served = read(checked(serving['endpoints'][endpoint]))
        release = read(checked(served['release']))
        files = {}
        for key, binding in release['files'].items():
            digest = binding['sha256']
            record = dict(binding=binding, bytes=Path(checked(binding)).stat().st_size, component=key)
            files[digest] = record
            unique_files[digest] = record
        releases[endpoint] = dict(serving=serving['endpoints'][endpoint], release=served['release'],
            files=files, unique_file_bytes=sum(v['bytes'] for v in files.values()),
            compiled_qualified=head['endpoints'][endpoint]['compiled_qualified'])
    for panel, qrole, rrole, qn in [('clean', 'dev', 'reference_clean', 2048), ('fitted', 'fitted_A', 'train_A_1000000', 512)]:
        qr, rr = base['roles'][qrole], base['roles'][rrole]
        qi, qf, ri, rf = [array(r[k]) for r, k in ((qr, 'ids'), (qr, 'families'), (rr, 'ids'), (rr, 'families'))]
        if len(qi) != qn or len(ri) != 1000000:
            raise ValueError('Original whole query/reference populations required')
        overview = array(rr['root'])
        qp, rp = [array(routes['roles'][role]['path']) for role in (qrole, rrole)]
        for endpoint in ('40960', '81920'):
            qb, rb = [head['endpoints'][endpoint]['roles'][role]['compiled'] for role in (qrole, rrole)]
            query_all, reference_all = array(qb), array(rb)
            for depth in range(1, 5):
                selected_profiles = [v for v in profiles.values() if v['definition']['panel'] == panel
                    and v['definition']['depth'] == depth and v['definition']['coordinates']['graph'] == 'compiled'
                    and v['definition']['coordinates']['updates'] == int(endpoint)]
                if len(selected_profiles) != 1:
                    raise ValueError('Missing or duplicated original compiled profile')
                profile_record = selected_profiles[0]
                expected = unbundle(profile_record['profile'])
                name = profile_record['definition']['profile_id']
                qm, rm = query_all[:, depth - 1], reference_all[:, depth - 1]
                qc, rc = qp[:, depth - 1], rp[:, depth - 1]
                before = rss_bytes()
                began = time.monotonic()
                trees = {node: (pos, cKDTree(rm[pos].astype(np.float64), leafsize=16, copy_data=True,
                    balanced_tree=True, compact_nodes=True)) for node, pos in groups(rc)}
                build_seconds = time.monotonic() - began
                temporary = out / 'scratch' / (name + '.pkl')
                began = time.monotonic()
                with temporary.open('xb') as handle:
                    pickle.dump(trees, handle, protocol=5)
                serialized = dict(binding=bind(temporary), bytes=temporary.stat().st_size)
                serialization_seconds = time.monotonic() - began
                del trees
                gc.collect()
                began = time.monotonic()
                with temporary.open('rb') as handle:
                    trees = pickle.load(handle)
                reload_seconds = time.monotonic() - began
                family_counts = {}
                for node, (positions, tree) in trees.items():
                    f, c = np.unique(rf[positions], return_counts=True)
                    family_counts[node] = dict(zip(f.tolist(), c.tolist()))
                reference_files = {}
                for key, binding in dict(ids=rr['ids'], families=rr['families'], overview=rr['root'], all_prefix_coordinates=rb).items():
                    reference_files[binding['sha256']] = dict(binding=binding, bytes=Path(checked(binding)).stat().st_size, component=key)
                union = dict(releases[endpoint]['files'])
                union.update(reference_files)
                indexes[name] = dict(reference_role=rrole, reference_rows=len(ri), reference_coordinates=rb,
                    reference_paths=routes['roles'][rrole]['path'], build_seconds=build_seconds,
                    serialize_seconds=serialization_seconds, reload_seconds=reload_seconds, serialized_index=serialized,
                    index_retired_after_measurement=True, baseline_worker_RSS_bytes=before, loaded_worker_RSS_bytes=rss_bytes(),
                    tree_coordinate_bytes=sum(t.data.nbytes for _, t in trees.values()), posting_bytes=sum(p.nbytes for p, _ in trees.values()),
                    served_dependency_file_union=union, served_dependency_plus_index_bytes=sum(v['bytes'] for v in union.values()) + serialized['bytes'],
                    scope='Actual supplied-embedding map files plus measured serialized3D indexes, IDs/families, retained root overview and all-prefix coordinate file used by the payload gather. Shared file hashes counted once. A smaller cache variant is not inferred.')
                budgets = expected['requested_budget']
                if budgets.shape != (qn, 6):
                    raise ValueError('All six original budgets required')
                search, encode_seconds, decode_seconds = [np.zeros((qn, 6), np.float64) for _ in range(3)]
                returned, byte_count, boundary = [np.zeros((qn, 6), np.int64) for _ in range(3)]
                eligible = np.zeros(qn, np.int64)
                top15 = np.full((qn, 15), -1, np.int64)
                digest = hashlib.sha256()
                examples = {}
                for row in range(qn):
                    node = int(qc[row])
                    positions, tree = trees.get(node, (np.empty(0, np.int64), None))
                    excluded = family_counts.get(node, {}).get(int(qf[row]), 0)
                    eligible[row] = len(positions) - excluded
                    query = qm[row].astype(np.float64)
                    for col, budget in enumerate(budgets[row]):
                        began = time.monotonic()
                        chosen = np.empty(0, np.int64)
                        count = min(int(budget), int(eligible[row]))
                        if count:
                            distance, _ = tree.query(query, k=min(count + excluded, len(positions)), workers=1)
                            local = np.asarray(tree.query_ball_point(query, _expanded_radius(float(np.atleast_1d(distance)[-1]), 3), workers=1), np.int64)
                            candidate = positions[local]
                            legal = (ri[candidate] != qi[row]) & (rf[candidate] != qf[row])
                            candidate, local = candidate[legal], local[legal]
                            delta = tree.data[local] - query
                            squared = delta[:, 0] * delta[:, 0]
                            for axis in (1, 2):
                                squared = squared + delta[:, axis] * delta[:, axis]
                            order = np.lexsort((ri[candidate], squared))
                            if len(order) < count:
                                raise AssertionError('Index omitted eligible3D rows')
                            boundary[row, col] = int((squared <= squared[order[count - 1]]).sum())
                            chosen = candidate[order[:count]]
                        ids, ov, detail = ri[chosen], overview[chosen], rm[chosen]
                        returned[row, col] = count
                        if col == 0:
                            top15[row, :count] = ids
                        search[row, col] = time.monotonic() - began
                        began = time.monotonic()
                        blob = payload(dict(release=releases[endpoint]['release']['sha256'], profile=name,
                            query_stable_id=int(qi[row]), requested_budget=int(budget)), ids, ov, detail, node)
                        encode_seconds[row, col] = time.monotonic() - began
                        began = time.monotonic()
                        header, recovered = decoded(blob)
                        decode_seconds[row, col] = time.monotonic() - began
                        if (not np.array_equal(recovered['stable_id'], ids) or not np.array_equal(recovered['overview'].view(np.uint32), ov.view(np.uint32))
                            or not np.array_equal(recovered['detail'].view(np.uint32), detail.view(np.uint32)) or not np.all(recovered['prefix'] == node)):
                            raise AssertionError('3D point payload does not roundtrip')
                        byte_count[row, col] = len(blob)
                        digest.update(blob)
                        if row == 0:
                            example = out / 'retained' / (name + '-B' + str(int(budget)) + '.bin')
                            example.write_bytes(blob)
                            examples[str(int(budget))] = bind(example)
                if not np.array_equal(top15, expected['map_top15_reference_ids']) or not np.array_equal(eligible, expected['eligible_reference_count']) or not np.array_equal(returned, expected['actual_budget']):
                    raise AssertionError('Wholepanel original index/profile parity differs: ' + name)
                measurements = dict(search_seconds=search, serialization_seconds=encode_seconds, decode_seconds=decode_seconds,
                    returned_rows=returned, serialized_payload_bytes=byte_count, eligible_reference_count=eligible,
                    requested_budget=budgets, boundary_rows=boundary)
                folder = out / 'retained' / name
                folder.mkdir()
                write(folder / 'measurements.json', bundle(folder / 'measurements.npz', measurements))
                cases[name] = dict(profile=profile_record['profile'], measurements=bind(folder / 'measurements.json'), examples=examples,
                    all_responses_sha256=digest.hexdigest(), all_query_top15_payload_budget_exact=True, all_payloads_roundtripped=True,
                    summaries={key: [distribution(value[:, col]) for col in range(6)] for key, value in measurements.items() if value.ndim == 2},
                    queries=qn, row_bytes=ROW.itemsize, index_key=name,
                    timing_scope='Search includes source-family filtering, deterministic tied-ID choice and returned arrays; encode and zero-copy decode timed separately. Validation comparisons and digest hashing excluded from component timers but included in worker receipt.')
                temporary.unlink()
                del trees, family_counts, expected
                gc.collect()
                write(out / 'progress.json', dict(completed=list(cases), arm=spec['arm']))
    if len(cases) != 16 or len(indexes) != 16:
        raise AssertionError('Both head checkpoints, allfourprefixes and both original panels required')
    graph = read(checked(spec['graph_result']))['result']
    return dict(arm=spec['arm'], cases=cases, indexes=indexes, releases=releases,
        unique_model_and_PCA_files=unique_files, unique_model_and_PCA_bytes=sum(v['bytes'] for v in unique_files.values()),
        known_information_union=graph['exposure_union'], inherited_parent=science['source']['root'],
        source_pretraining_cost='Unknown upstream embedding-pretraining exposure and costs, not zero.',
        cost_attribution='Existing parent cost is inherited, never recharged. New PCA/encoder/router/probe/head/index/projection/evaluation costs remain task receipts, charged once by the queue. Saved same-hash model/PCA dependencies counted once per deployment union.',
        scope='Original saved compiled3D products, both head checkpoints and allfourprefixes. Supplied embedding boundary. Scientific fractional ties unchanged; selected delivery IDs use original distance/stableID ordering. Repeatable indexes retired with hash and exact rebuild sources. Worker RSS is not an isolated allocator peak; no network/browser cost.',
        peak_worker_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024)


def main(path):
    spec = read(path)
    out = Path(spec['output'])
    (out / 'retained').mkdir(parents=True, exist_ok=True)
    (out / 'scratch').mkdir(exist_ok=True)
    guard = threadpool_limits(1)
    started = time.monotonic()
    try:
        resolve_producers(spec)
        result = run(spec, out)
        write(out / 'result.json', dict(status='complete', result=result, elapsed_seconds=time.monotonic() - started))
    except BaseException as exc:
        write(out / 'result.json', dict(status='failed', error=str(exc), traceback=traceback.format_exc(), scientific_rejection=False,
            elapsed_seconds=time.monotonic() - started))
        raise


if __name__ == '__main__':
    main(sys.argv[1])
