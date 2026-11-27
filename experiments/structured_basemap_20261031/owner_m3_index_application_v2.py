"""Original M3 index consumer: query identity lives in separately bound profile fields."""
from pathlib import Path
import gc
import hashlib
import pickle
import resource
import sys
import time
import traceback
from .durable_common import bind, checked, read, write
from .owner_m3_final_projection_v1 import completed


def information(spec, science, source, data, np):
    direct = np.load(checked(source['roles']['ids']), allow_pickle=False)
    evaluation_train = np.load(checked(data['roles']['train_A_1000000']['ids']), allow_pickle=False)
    if len(direct) != 1000000 or not np.array_equal(direct, evaluation_train) or len(np.unique(direct)) != len(direct):
        raise ValueError('Original unique1M candidate support differs')
    incumbent = science['incumbents'][spec['dataset']]
    support = np.load(checked(incumbent['source_support']['ids']), allow_pickle=False)
    if len(support) != 4000000 or len(np.unique(support)) != len(support) or not np.array_equal(support[:len(direct)], direct):
        raise ValueError('Original nested4M incumbent support differs')
    roles = read(checked(source['source_identity']['roles']))
    manifest = read(checked(source['source_identity']['source_manifest']))
    pca = spec.get('inherited_PCA')
    if pca:
        audit = read(checked(pca['identity_audit']))
        if (audit['status'] != 'verified' or audit['fit_rows'] != 6000000
                or not audit['fit_ids_equal_nested_6m_membership']
                or 'inheritedprotectedclosurealreadyremoved' not in roles['role_identity_checks']):
            raise ValueError('Inherited disjoint6M PCA audit required')
        checked(pca['model'])
    return dict(candidate_direct_support=source['roles']['ids'], candidate_direct_rows=1000000,
        candidate_original_graph=source['original_graph'], candidate_source_graph_rows=1000000,
        candidate_known_fitting_union_rows=7000000 if pca else 1000000,
        incumbent_direct_support=incumbent['source_support'], incumbent_direct_rows=4000000,
        incumbent_known_fitting_union_rows=10000000 if pca else 4000000,
        candidate_training_fresh=True, candidate_teacher_or_incumbent_weights=False,
        source_identity=source['source_identity'], source_provenance=manifest['source'],
        inherited_PCA=pca, upstream_encoder_training_identity_overlap='unknown',
        analysis_roles=data['roles'],
        scope='Candidates fit the original1M embeddings and existing graph. Learned slots are parameters, not stored examples. F0 is the inherited4M fit, not a matched1M control. MONET additionally inherits the audited disjoint6M PCA fit; protected arrays are not opened. Calibration, development and clean reference uses are analysis/search roles, not candidate training. Historical encoder/PCA production costs remain unknown. No graph or source embedding lookup is used by the frozen canonical768 placement function.')


def select(tree, point, ri, rf, query_id, query_family, budget, np, excluded=None):
    from .architecture_rank_v1 import _expanded_radius
    if excluded is None:
        excluded = int(np.count_nonzero(rf == query_family))
    # Identity exclusion is covered by family exclusion, as verified at entry.
    count = min(int(budget), len(ri)-excluded)
    if count == 0:
        return np.empty(0, np.int64), np.empty(0, np.float64), 0, 0, 0
    distances, _ = tree.query(point, k=min(count+excluded, len(ri)), workers=1)
    positions = np.asarray(tree.query_ball_point(point,
        _expanded_radius(float(np.atleast_1d(distances)[-1]), 3), workers=1), np.int64)
    positions = positions[(ri[positions] != query_id) & (rf[positions] != query_family)]
    delta = tree.data[positions]-point
    squared = delta[:, 0]*delta[:, 0]
    for axis in (1, 2):
        squared = squared+delta[:, axis]*delta[:, axis]
    order = np.lexsort((ri[positions], squared))
    if len(order) < count:
        raise AssertionError('Exact index omitted legal requested rows')
    cutoff = squared[order[count-1]]
    chosen = order[squared[order] <= cutoff]
    strict = int(np.count_nonzero(squared < cutoff))
    return positions[chosen], squared[chosen], count, strict, len(chosen)-strict


def index_fixture(np, cKDTree):
    # Three equal-distance legal boundary records: all must be transmitted,
    # even though stable-ID top2 returns only the first two.
    coordinates = np.asarray([[0,0,0],[1,0,0],[-1,0,0],[0,1,0],[9,0,0]], np.float32)
    ids = np.asarray([0,30,10,20,40], np.int64)
    families = np.asarray([0,1,2,3,4], np.int64)
    selected, squared, count, strict, ties = select(cKDTree(coordinates), coordinates[0], ids, families, 0, 0, 2, np)
    if not (np.array_equal(ids[selected], [10,20,30]) and np.array_equal(squared, [1,1,1])
            and count == 2 and strict == 0 and ties == 3):
        raise AssertionError('Complete-boundary synthetic index check failed')
    return dict(complete_boundary_rows=3, requested_rows=2, self_family_excluded=True)


def run(spec, out, np):
    from scipy.spatial import cKDTree
    from .owner_p3_index_application_v1 import array, inventory, encode, decode, ROW, rss
    from .owner_r4_profiles_v1 import unbundle
    from .owner_r4_truth_v1 import bundle
    data, data_binding = completed(**spec['evaluation_source'])
    profiles, profile_binding = completed(**spec['profiles'])
    science = read(checked(spec['scientific']))
    source = read(checked(spec['source_result']))['result']['datasets'][spec['dataset']]
    if profiles['scientific'] != spec['scientific'] or profiles['dataset'] != spec['dataset']:
        raise ValueError('Original scientific profile identity differs')
    fixture = index_fixture(np, cKDTree)
    info = information(spec, science, source, data, np)
    roster = [p for p in science['profiles'] if p['dataset'] == spec['dataset']]
    if set(profiles['records']) != {p['profile_id'] for p in roster} or len(roster) != 12:
        raise ValueError('All12 original profiles required')
    records, indexes, union = {}, {}, []
    for arm in ('F0', 'O6', 'A2', 'M256'):
        for reference_role in ('reference_clean', 'train_A_1000000'):
            panels = ('primary',) if reference_role == 'reference_clean' else ('fitted', 'unseen')
            cases = [v for v in profiles['records'].values()
                     if v['definition']['map'] == arm and v['definition']['query_panel'] in panels]
            if len(cases) != len(panels):
                raise ValueError('Original reference/panel roster differs')
            reference_binding = cases[0]['reference_coordinates']
            if any(v['reference_coordinates'] != reference_binding for v in cases):
                raise ValueError('Shared original reference coordinates differ')
            before = rss()
            ri, rf = [array(data['roles'][reference_role][key]) for key in ('ids', 'families')]
            reference = array(reference_binding)
            if len(ri) != 1000000 or reference.shape != (len(ri), 3) or len(np.unique(ri)) != len(ri):
                raise ValueError('Original full unique1M reference required')
            id_order = np.argsort(ri, kind='stable')
            sorted_ids = ri[id_order]
            family_ids, family_n = np.unique(rf, return_counts=True)
            family_counts = dict(zip(family_ids.tolist(), family_n.tolist()))
            start = time.monotonic()
            tree = cKDTree(reference, balanced_tree=True, compact_nodes=True)
            build_seconds = time.monotonic()-start
            name = arm+'-'+reference_role
            index_path = out/'scratch'/(name+'-index.pkl')
            start = time.monotonic()
            with index_path.open('xb') as handle:
                pickle.dump(tree, handle, protocol=5)
            serialization_seconds = time.monotonic()-start
            index_binding, index_bytes = bind(index_path), index_path.stat().st_size
            del tree
            gc.collect()
            start = time.monotonic()
            with index_path.open('rb') as handle:
                tree = pickle.load(handle)
            reload_seconds = time.monotonic()-start
            index_rss = rss()
            for entry in cases:
                key = entry['definition']['profile_id']
                panel = entry['definition']['query_panel']
                role = 'fitted_A' if panel == 'fitted' else 'dev'
                n = 4096 if panel == 'primary' else 512
                expected = unbundle(entry['profile'])
                qi, qf = [array(data['roles'][role][k])[:n] for k in ('ids','families')]
                query = array(entry['query_coordinates'])[:n]
                if (entry['source'] != data_binding or not np.array_equal(array(entry['query_ids']), qi)
                        or not np.array_equal(array(entry['query_families']), qf)):
                    raise ValueError('Original complete query/profile identity differs')
                positions = np.searchsorted(sorted_ids, qi)
                same = (positions < len(ri)) & (sorted_ids[np.minimum(positions, len(ri)-1)] == qi)
                if np.any(rf[id_order[positions[same]]] != qf[same]):
                    raise ValueError('Same-ID family identity differs')
                dependencies = [entry['model'], reference_binding, data['roles'][reference_role]['ids'],
                    data['roles'][reference_role]['families']] + list(spec['placement_sources'][arm].values())
                files = inventory(dependencies)
                union.extend(dependencies)
                search, encoding, decoding = [np.zeros((n,6), np.float64) for _ in range(3)]
                sizes, returned, stricts, ties = [np.zeros((n,6), np.int64) for _ in range(4)]
                stream, examples = hashlib.sha256(), {}
                started_cpu = time.process_time()
                for row in range(n):
                    excluded = family_counts.get(int(qf[row]), 0)
                    eligible = len(ri)-excluded
                    if eligible != expected['eligible_reference_count'][row]:
                        raise AssertionError('Full legal reference count differs')
                    point = query[row].astype(np.float64)
                    for col, budget in enumerate(expected['requested_budget'][row]):
                        started = time.monotonic()
                        chosen, squared, count, strict, tie = select(tree, point, ri, rf, qi[row], qf[row], budget, np, excluded)
                        ids, coordinates = ri[chosen], reference[chosen]
                        search[row,col] = time.monotonic()-started
                        if count != expected['actual_budget'][row,col]:
                            raise AssertionError('Requested scientific budget differs')
                        if col == 0 and (not np.array_equal(ids[:count], expected['map_top15_reference_ids'][row,:count])
                                or not np.array_equal(squared[:count], expected['map_top15_distance_squared'][row,:count])):
                            raise AssertionError('Saved exact scientific top15 differs')
                        started = time.monotonic()
                        blob = encode(dict(model=entry['model']['sha256'], reference=reference_binding['sha256'],
                            frame=arm, query_stable_id=int(qi[row]), requested_budget=int(budget),
                            tie_policy='complete exact boundary block; stable prefix is a separate product',
                            strict_rows=strict, boundary_rows=tie,
                            scientific_boundary_fraction=(count-strict)/tie if tie else 0), ids, coordinates)
                        encoding[row,col] = time.monotonic()-started
                        started = time.monotonic()
                        _, decoded = decode(blob)
                        decoding[row,col] = time.monotonic()-started
                        if (not np.array_equal(decoded['stable_id'], ids)
                                or not np.array_equal(decoded['coordinate'].view(np.uint32), coordinates.view(np.uint32))):
                            raise AssertionError('Complete transmitted coordinates or IDs differ')
                        sizes[row,col], returned[row,col], stricts[row,col], ties[row,col] = len(blob), len(ids), strict, tie
                        stream.update(blob)
                        if row == 0:
                            path = out/'retained'/(key+'-B'+str(int(budget))+'.bin')
                            path.write_bytes(blob)
                            examples[str(int(budget))] = bind(path)
                elapsed_cpu = time.process_time()-started_cpu
                path = out/'retained'/(key+'-measurements.json')
                write(path, bundle(path.with_suffix('.npz'), dict(search_seconds=search, encode_seconds=encoding,
                    decode_seconds=decoding, payload_bytes=sizes, returned_rows=returned,
                    strict_rows=stricts, boundary_tied_rows=ties, requested_budget=expected['requested_budget'],
                    query_ids=qi, query_families=qf, eligible_reference_count=expected['eligible_reference_count'])))
                records[key] = dict(definition=entry['definition'], original_profile=entry['profile'],
                    measurements=bind(path), queries=n, references=len(ri), index=name,
                    exact_top15_eligibility_budget=True, complete_boundary_payloads_roundtripped=True,
                    payload_stream_sha256=stream.hexdigest(), examples=examples,
                    canonical_placement_search_files=files,
                    served_file_union_plus_index_bytes=files['unique_content_bytes']+index_bytes,
                    optional_precanonical_PCA=spec.get('inherited_PCA'), measured_query_loop_CPU_seconds=elapsed_cpu,
                    latency_quantiles={label:{str(q):np.quantile(a,q,axis=0,method='linear').tolist()
                        for q in (.5,.95,.99,1.)} for label,a in [('search',search),('encode',encoding),('decode',decoding)]},
                    payload_bytes_mean=sizes.mean(0).tolist(), payload_rows_mean=returned.mean(0).tolist(),
                    payload_quantiles={str(q):np.quantile(sizes,q,axis=0,method='linear').tolist() for q in (.5,.95,.99,1.)},
                    payload_row_bytes=ROW.itemsize, source_worker_RSS_before_index=before,
                    index_loaded_worker_RSS_bytes=index_rss,
                    cumulative_worker_peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)
                write(out/'progress.json', dict(completed_profiles=list(records)))
                del expected, query, decoded, blob
            indexes[name] = dict(serialized=index_binding, bytes=index_bytes,
                build_seconds=build_seconds, serialization_seconds=serialization_seconds,
                reload_seconds=reload_seconds, retired_repeatable_index=True,
                reference_coordinates=reference_binding, reference_role=data['roles'][reference_role])
            index_path.unlink()
            del tree, reference, ri, rf, sorted_ids, id_order
            gc.collect()
    return dict(dataset=spec['dataset'], scientific=spec['scientific'], original_profiles=profile_binding,
        evaluation_source=data_binding, records=records, indexes=indexes, fixture=fixture,
        information=info, all_products_existing_file_union=inventory(union),
        all_indexes_serialized_bytes=sum(v['bytes'] for v in indexes.values()),
        scope='All12 original profiles/source: four final3D maps,4096 primary+512 fitted+512 unseen, both complete1M references, six budgets. Actual encoded payloads include every exact boundary tie; fractional scientific recall is unchanged, and stable-ID topB is separately checked. Family/self exclusions and top15 saved-coordinate distance parity hold. Indexes are serialized and reloaded then retired as repeatable scratch. Canonical source code/weights/reference/ID/family file unions exclude framework installation, OS caches and research-only optimizer/graph/high-dimensional caches. No network/browser or controlled disk-cold claim.')


def main(path):
    spec = read(path)
    out = Path(spec['output'])
    (out/'retained').mkdir(parents=True, exist_ok=True)
    (out/'scratch').mkdir(exist_ok=True)
    start = time.monotonic()
    try:
        from .owner_p4_worker_v1 import environment
        np, torch, guard = environment(spec)
        result = run(spec, out, np)
        write(out/'result.json', dict(status='complete', result=result, elapsed_seconds=time.monotonic()-start))
    except BaseException as exc:
        write(out/'result.json', dict(status='failed', error=str(exc), traceback=traceback.format_exc(),
            scientific_rejection=False, elapsed_seconds=time.monotonic()-start))
        raise


if __name__ == '__main__':
    main(sys.argv[1])
