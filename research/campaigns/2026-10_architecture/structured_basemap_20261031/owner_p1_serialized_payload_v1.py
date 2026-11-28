"""P1 complete six-budget index/payload costs on both original populations."""
from pathlib import Path
import gc
import hashlib
import resource
import pickle
import sys
import time
import traceback
import numpy as np
from scipy.spatial import cKDTree
from threadpoolctl import threadpool_limits
from .durable_common import bind, checked, read, write
from .owner_p1_profiles_v1 import unbundle
from .owner_r4_truth_v1 import bundle
from .owner_m2_payload_cost_v1 import groups
from .architecture_rank_v1 import _expanded_radius
from .point_payload_v1 import encode, decode, ROW


def array(binding):
    return np.load(checked(binding), allow_pickle=False)


def run(spec, out):
    cached = read(spec['source_cache_result'])['result']
    projection = read(spec['projection_result'])['result']
    scoring = read(checked(spec['scoring']))
    records = {}
    projection_binding=bind(spec['projection_result'])
    for panel, role, n in [('clean', 'reference_clean', 2048), ('unseen_fitted', 'train_A_1000000', 512)]:
        ri, rf = [array(cached['roles'][role][k]) for k in ('ids', 'families')]
        qi, qf = [array(cached['roles']['dev'][k])[:n] for k in ('ids', 'families')]
        profiles = read(spec['profile_results'][panel])['result']['profiles']
        for definition in scoring['maps']:
            name = definition['id']
            ident = name+'--'+panel
            if ident not in profiles:
                raise ValueError('Original completed profile missing: '+ident)
            membership = definition['membership']
            key = 'root2' if definition['coordinate'] == 'retained-small-A4M-root2' else definition['coordinate']
            begin = time.monotonic()
            rm = array(projection['coordinates'][role][key])
            root_reference=array(projection['coordinates'][role]['root2'])
            qm = array(projection['coordinates']['dev'][key])[:n]
            rc = np.zeros(len(ri), np.int32) if membership is None else array(projection['memberships'][membership][role])
            qc = np.zeros(n, np.int32) if membership is None else array(projection['memberships'][membership]['dev'])[:n]
            indices = {owner:(pos, cKDTree(rm[pos].astype(np.float64), leafsize=16, copy_data=True, balanced_tree=True, compact_nodes=True)) for owner, pos in groups(rc)}
            build = time.monotonic()-begin
            temp = out/'scratch'/(ident+'.pkl')
            begin = time.monotonic()
            with temp.open('xb') as handle:
                pickle.dump(indices, handle, protocol=5)
            serialization = time.monotonic()-begin
            serialized = dict(**bind(temp), bytes=temp.stat().st_size)
            del indices
            gc.collect()
            begin = time.monotonic()
            with temp.open('rb') as handle:
                indices = pickle.load(handle)
            reload = time.monotonic()-begin
            family_counts = {}
            for owner, (positions, tree) in indices.items():
                families, counts = np.unique(rf[positions], return_counts=True)
                family_counts[owner] = dict(zip(families.tolist(), counts.tolist()))
            expected = unbundle(profiles[ident]['profile'])
            requested = expected['requested_budget']
            times = np.zeros((n, 6), np.float64)
            returned = np.zeros((n, 6), np.int64)
            boundaries = np.zeros((n, 6), np.int64)
            payload = np.zeros(n, np.int64)
            top = np.full((n, 15), -1, np.int64)
            serialization_times=np.zeros((n,6),np.float64);payload_bytes=np.zeros((n,6),np.int64);payload_chain=hashlib.sha256();examples={}
            for row in range(n):
                owner = int(qc[row])
                if owner not in indices:
                    continue
                positions, tree = indices[owner]
                excluded = family_counts[owner].get(int(qf[row]), 0)
                payload[row] = len(positions)-excluded
                query = qm[row].astype(np.float64)
                for col, budget in enumerate(requested[row]):
                    begin = time.monotonic()
                    selected_positions=np.empty(0,np.int64);ids=np.empty(0,np.uint64);coordinates=np.empty((0,2),np.float32)
                    count = min(int(budget), int(payload[row]))
                    k = min(count+excluded, len(positions))
                    if count and k:
                        distance, _ = tree.query(query, k=k, workers=1)
                        local = np.asarray(tree.query_ball_point(query, _expanded_radius(float(np.atleast_1d(distance)[-1]), 2), workers=1), np.int64)
                        candidate = positions[local]
                        legal = (ri[candidate] != qi[row]) & (rf[candidate] != qf[row])
                        candidate, local = candidate[legal], local[legal]
                        delta = tree.data[local]-query
                        squared = delta[:, 0]*delta[:, 0]+delta[:, 1]*delta[:, 1]
                        order = np.lexsort((ri[candidate], squared))
                        if len(order) < count:
                            raise AssertionError('Missing eligible budget rows')
                        boundaries[row, col] = int((squared <= squared[order[count-1]]).sum())
                        chosen = order[:count]
                        selected_positions=candidate[chosen]
                        ids = np.array(ri[selected_positions], copy=True)
                        coordinates = np.array(tree.data[local[chosen]], dtype=np.float32, copy=True)
                        returned[row, col] = len(ids)
                        if col == 0:
                            top[row, :count] = ids
                    times[row, col] = time.monotonic()-begin
                    begun=time.monotonic()
                    blob=encode(dict(release=projection_binding,map=name,reference_panel=panel,query_stable_id=int(qi[row]),requested_budget=int(budget)),ids,root_reference[selected_positions],coordinates,owner)
                    serialization_times[row,col]=time.monotonic()-begun;payload_bytes[row,col]=len(blob)
                    header,decoded=decode(blob)
                    if not np.array_equal(decoded['stable_id'],ids) or not np.array_equal(decoded['overview'].view(np.uint32),root_reference[selected_positions].view(np.uint32)) or not np.array_equal(decoded['detail'].view(np.uint32),coordinates.view(np.uint32)) or not np.all(decoded['chart']==owner):raise AssertionError('Complete display payload roundtrip differs')
                    payload_chain.update(blob)
                    if row==0:
                        example=out/'retained'/f'{ident}-B{int(budget)}-example.bin'
                        with example.open('xb') as f:f.write(blob)
                        examples[str(int(budget))]=bind(example)
            if not np.array_equal(top, expected['map_top15_reference_ids']) or not np.array_equal(payload, expected['eligible_reference_count']) or not np.array_equal(returned, expected['actual_budget']):
                raise AssertionError('Original top15/payload/budgets differ: '+ident)
            folder = out/'retained'/ident
            folder.mkdir()
            write(folder/'measurements.json', bundle(folder/'measurements.npz', dict(seconds=times, returned_rows=returned, boundary_rows=boundaries, payload_rows=payload, requested_budget=requested,serialization_seconds=serialization_times,serialized_payload_bytes=payload_bytes)))
            records[ident] = dict(complete_display_payload=dict(row_bytes=ROW.itemsize,format='BMAPV1\0\0 + u32headerlength + UTF8JSONmetadata + packedlittleendian rows',content='StableID, rootoverview2D, detail2D, signed16bitchart; release binding/map/refpanel/query/requestedbudget inheader',examples=examples,all_responses_stream_sha256=payload_chain.hexdigest(),roundtrip_all_rows=True,serialization_seconds_total=serialization_times.sum(0).tolist(),serialization_seconds_quantiles={str(p):np.quantile(serialization_times,p,axis=0,method='higher').tolist() for p in (.5,.95,.99,1)},mean_bytes=payload_bytes.mean(0).tolist(),maximum_bytes=payload_bytes.max(0).tolist()),
                numerical_worker_cumulative_peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
                map=definition, panel=panel, queries=n, references=len(ri),
                profile=profiles[ident]['profile'], measurements=bind(folder/'measurements.json'),
                serialized_index=serialized, index_build_seconds=build, index_serialize_seconds=serialization,
                index_reload_seconds=reload, repeatable_index_retired=True,
                search_seconds_total=times.sum(axis=0).tolist(),
                search_seconds_quantiles={str(p):np.quantile(times, p, axis=0, method='higher').tolist() for p in (.5, .9, .95, .99, 1)},
                mean_returned_rows=returned.mean(axis=0).tolist(), payload_mean=float(payload.mean()),
                budget_labels=expected['budget_labels'].tolist(), distinct_requested_budgets=np.unique(requested, axis=0).tolist(),
                ID_and_FP32_detail_bytes_per_row=16, optional_separate_overview_coordinate_bytes_per_row=8,
                exact_all_query_top15_payload_and_actual_budget_profile_parity=True)
            temp.unlink()
            del indices, rm, qm, expected, root_reference
            gc.collect()
            write(out/'progress.json', dict(completed=list(records)))
    if len(records) != 40:
        raise ValueError('All20 original maps at both reference populations required')
    return dict(cases=records, scientific=spec['scientific'], scoring=spec['scoring'],
        scope='Additive serialized complete display payload measurement over the original six-budget index roster; all bytes roundtrip, samples retained, everyresponse included in streaming digest. Encode timing includes overview gather, explicit metadata/header and owned packed bytes; decode/audit separately charged. Search time and serialization time separate. No transport/browser timing. Completes the six-budget cost boundary: all20 maps ×clean2048/unseen-to-training512, each full1M references. Whole-query fixed coordinate function and exact exclusions retained. Original fractional tie law remains quality; deterministic stable-ID prefixes used for payload. Timed loaded search includes ID/FP32 detail gather; setup/family counts/hash costs separately charged by whole task. Indexes embed FP64 coordinates/positions; optional overview and inference parameters separate. No source placement/network/browser or disk-cold latency claim. Retired repeatable indexes retain hashes/sizes and original coordinate rebuild evidence; no changed model/gate.')


def main(path):
    spec = read(path)
    out = Path(spec['output'])
    (out/'retained').mkdir(parents=True, exist_ok=True)
    (out/'scratch').mkdir(exist_ok=True)
    guard = threadpool_limits(1)
    started = time.monotonic()
    try:
        result = run(spec, out)
        write(out/'result.json', dict(status='complete', result=result, elapsed_seconds=time.monotonic()-started))
    except BaseException as exc:
        write(out/'result.json', dict(status='failed', error=str(exc), traceback=traceback.format_exc(), scientific_rejection=False, elapsed_seconds=time.monotonic()-started))
        raise


if __name__ == '__main__':
    main(sys.argv[1])
