"""H38: exact base-plus-arrivals lookup without changing a fixed chart."""
from .common import *
from . import window_spatial_lookup as kernel
import numpy as np
import scipy
import resource
import sys
import time

REG = ROOT/'registrations/hierarchy-window-index-updates-v1.json'
QUAL = ROOT/'reports/hierarchy-window-index-updates-qualification-v1.json'
ENROLLED = ROOT/'audits/hierarchy-window-index-updates-enrollment-v1.json'
EXPERIMENT = 'UC-B2-H38-window-index-updates-v1'
BUDGETS = (15, 250, 2000)
SNAPSHOTS = (0, 1, 32, 256, 512)
BATCHES = (1, 32, 512)


def directory(ds):
    return ROOT/'hierarchy'/ds/'window-index-updates-v1'


def array_sha(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def registry():
    r = read(REG)
    for b in r['sources']:
        checked(b)
    return r


def static_lookup(index, queries, owners, query_ids, k):
    """Fetch one spare from the qualified static index, then remove own ID."""
    raw, counts = index.lookup(queries, owners, k+1)
    result = np.empty((len(raw), k), np.int64)
    for i, positions in enumerate(raw):
        eligible = positions[index.ids[positions] != query_ids[i]]
        assert len(eligible) >= k
        result[i] = eligible[:k]
    return result, counts


def dense(index, queries, owners, query_ids, k):
    result = []
    for q, owner, identity in zip(queries, owners, query_ids):
        positions = np.flatnonzero((index.owner == owner) & (index.ids != identity))
        assert len(positions) >= k
        result.append(positions[np.lexsort((index.ids[positions], kernel.squared(q, index.z[positions])))[:k]])
    return np.asarray(result, np.int64)


class BufferedIndex:
    """One immutable base tree per window plus a bounded coordinate buffer."""
    def __init__(self, coordinates, ids, owners):
        ids = np.asarray(ids, np.int64)
        assert np.unique(ids).size == len(ids)
        self.base = kernel.WindowIndex(coordinates, ids.copy(), np.asarray(owners).copy())
        self.sorted_base_ids = np.sort(ids)
        self.z = np.empty((0, self.base.z.shape[1]), np.float64)
        self.ids = np.empty(0, np.int64)
        self.owner = np.empty(0, self.base.owner.dtype)

    def append(self, coordinates, ids, owners):
        z = np.asarray(coordinates, np.float64)
        ids = np.asarray(ids, np.int64)
        owners = np.asarray(owners, self.base.owner.dtype)
        assert z.shape == (len(ids), self.base.z.shape[1]) and owners.shape == ids.shape
        assert len(self.ids)+len(ids) <= 512
        assert np.isfinite(z).all() and (len(z) == 0 or np.abs(z).max() < 1e6)
        assert np.unique(ids).size == len(ids) and not np.isin(ids, self.ids).any()
        p = np.searchsorted(self.sorted_base_ids, ids)
        assert not np.any(self.sorted_base_ids[np.minimum(p, len(self.sorted_base_ids)-1)] == ids)
        assert all(int(v) in self.base.windows for v in np.unique(owners))
        # Copy only the bounded arrivals; the base trees and coordinates stay intact.
        self.z = np.concatenate((self.z, z))
        self.ids = np.concatenate((self.ids, ids))
        self.owner = np.concatenate((self.owner, owners))

    def lookup(self, queries, owners, query_ids, k):
        base_positions, base_counts = static_lookup(self.base, queries, owners, query_ids, k)
        result = np.empty_like(base_positions)
        counts = np.empty(len(queries), np.int64)
        for row, (q, owner, identity, positions) in enumerate(zip(queries, owners, query_ids, base_positions)):
            delta = np.flatnonzero((self.owner == owner) & (self.ids != identity))
            distances = np.r_[kernel.squared(q, self.base.z[positions]), kernel.squared(q, self.z[delta])]
            identities = np.r_[self.base.ids[positions], self.ids[delta]]
            combined = np.r_[positions, len(self.base.ids)+delta]
            result[row] = combined[np.lexsort((identities, distances))[:k]]
            counts[row] = base_counts[row]+len(delta)
        return result, counts


def combined(buffer):
    return (np.concatenate((buffer.base.z, buffer.z)),
            np.concatenate((buffer.base.ids, buffer.ids)),
            np.concatenate((buffer.base.owner, buffer.owner)))


def qualify():
    start = time.monotonic(); registry()
    rng = np.random.default_rng(301038)
    cases = []
    for windows in (4, 16):
        n = windows*128
        for kind in ('random', 'duplicates', 'all_tied', 'near_ulp'):
            z = rng.normal(size=(n+64, 3)); owners = np.arange(n+64) % windows
            ids = rng.permutation(n+64).astype(np.int64)*17+109
            if kind in ('duplicates', 'all_tied'):
                z[:n//2 if kind == 'duplicates' else len(z)] = 0
                z[n:] = 0
            if kind == 'near_ulp':
                z[:] = 0; z[:, 0] = 1.; z[::2, 0] = np.nextafter(1., 2.); z[::3, 0] = np.nextafter(1., 0.)
            buffer = BufferedIndex(z[:n], ids[:n], owners[:n]); base_hash = array_sha(buffer.base.z)
            buffer.append(z[n:n+1], ids[n:n+1], owners[n:n+1])
            buffer.append(z[n+1:], ids[n+1:], owners[n+1:])
            full = kernel.WindowIndex(*combined(buffer))
            ix = np.r_[np.arange(windows), np.arange(n, n+64), np.arange(windows)]
            qids = ids[ix].copy(); qids[-windows:] = -np.arange(windows)-1
            for k in (1, 15, 64):
                got, _ = buffer.lookup(z[ix], owners[ix], qids, k)
                static, _ = static_lookup(full, z[ix], owners[ix], qids, k)
                expected = dense(full, z[ix], owners[ix], qids, k)
                assert np.array_equal(got, expected) and np.array_equal(static, expected)
                reorder = np.r_[len(ix)-1:-1:-1, 0, 7, 7]
                changed, _ = buffer.lookup(z[ix][reorder], owners[ix][reorder], qids[reorder], k)
                singleton, _ = buffer.lookup(z[ix][:1], owners[ix][:1], qids[:1], k)
                assert np.array_equal(changed, got[reorder]) and np.array_equal(singleton, got[:1])
                # Arrival order changes positions, never the resulting stable IDs.
                reverse = BufferedIndex(z[:n], ids[:n], owners[:n])
                reverse.append(z[n:][::-1], ids[n:][::-1], owners[n:][::-1])
                rp, _ = reverse.lookup(z[ix], owners[ix], qids, k)
                reverse_ids = np.r_[reverse.base.ids, reverse.ids]
                assert np.array_equal(reverse_ids[rp], full.ids[got])
                cases.append(dict(windows=windows, kind=kind, k=k, queries=len(ix),
                    dense_exact=True, self_exclusion_exact=True, request_order_exact=True,
                    arrival_order_stable_ids_exact=True))
            before = [array_sha(a) for a in (buffer.z, buffer.ids, buffer.owner)]
            try:
                buffer.append(z[:1], ids[:1], owners[:1])
            except AssertionError:
                pass
            else:
                raise AssertionError('Duplicate existing ID accepted')
            assert before == [array_sha(a) for a in (buffer.z, buffer.ids, buffer.owner)]
            assert base_hash == array_sha(buffer.base.z)
    immutable(QUAL, dict(status='passed', registration=bind(REG), cases=cases,
        contract='Fixed 3D assigned-window Euclidean coordinates, unique int64 reference IDs, own-ID exclusion and explicit FP64 distances with stable-ID cutoff ties. Up to512 appended rows; no deletion/replacement/concurrent mutation contract.',
        elapsed_seconds=time.monotonic()-start, completed_utc=now()))


def run(ds):
    start = time.monotonic(); r = registry(); out = directory(ds); out.mkdir(parents=True, exist_ok=True)
    if not QUAL.exists() or read(QUAL).get('status') != 'passed':
        immutable(out/'updates.json', dict(status='complete', scientific_status='unresolved',
            registration=bind(REG), reason='Numerical qualification unavailable', completed_utc=now())); return
    inputs = r['inputs'][ds]; tick = time.monotonic()
    for b in inputs.values(): checked(b)
    identity_seconds = time.monotonic()-tick
    with np.load(checked(inputs['roles'])) as a:
        ri = np.asarray(a['reference_ids'][:1000000], np.int64)
        qi = np.asarray(a['query_ids'], np.int64)
        families = np.asarray(a['query_families'])
    with np.load(checked(inputs['state'])) as a:
        ro64 = a['reference_owner'][:1000000]; qo64 = a['query_owner']
    arrivals = np.arange(4096,4608); lookup = np.arange(4608,5120)
    assert len(qi) == len(families) == 5120
    assert len(np.unique(families[np.r_[arrivals,lookup]])) == 1024
    assert len(np.unique(np.r_[ri, qi[arrivals], qi[lookup]])) == 1001024
    cells = []; missing = []
    for name, windows in (('coarse16',16), ('fine64',64)):
        if time.monotonic()-start > 780:
            missing.append(dict(geometry=name, reason='Fewer than120s remain before cell')); continue
        tick = time.monotonic()
        with np.load(checked(inputs[name])) as a:
            rz = a['reference_dense']; qz = a['queries_dense']
        assert rz.shape == (1000000,3) and qz.shape == (5120,3)
        load_seconds = time.monotonic()-tick
        ro = ro64//(4 if windows == 16 else 1); qo = qo64//(4 if windows == 16 else 1)
        assert np.unique(ro).tolist() == list(range(windows))
        assert np.bincount(ro, minlength=windows).min() > max(BUDGETS)
        inherited = [v for v in read(inputs['old_lookup']['path'])['cells']
            if v['geometry'] == name and v['references'] == 1000000]
        assert len(inherited) == 1
        assert array_sha(rz) == inherited[0]['coordinate_sha256']
        assert array_sha(qz[4096:5120]) == inherited[0]['query_coordinate_sha256']
        assert array_sha(ri) == inherited[0]['reference_ids_sha256']
        assert array_sha(qi[4096:5120]) == inherited[0]['calibration_ids_sha256']
        hashes = [array_sha(a) for a in (rz, ri, ro, qz, qi, qo)]
        tick = time.monotonic(); buffer = BufferedIndex(rz, ri, ro); base_build = time.monotonic()-tick
        reference_witness = np.array([np.flatnonzero(ro == w)[0] for w in range(windows)])
        observations = []; snapshots = []; old = 0; finish = True
        for count in SNAPSHOTS:
            if time.monotonic()-start > 810:
                missing.append(dict(geometry=name, arrivals=count, reason='Fewer than90s remain before snapshot')); finish=False; break
            chunk = arrivals[old:count]; tick = time.monotonic()
            if len(chunk): buffer.append(qz[chunk], qi[chunk], qo[chunk])
            append_seconds = time.monotonic()-tick
            tick = time.monotonic(); arrays = combined(buffer); assembly_seconds = time.monotonic()-tick
            tick = time.monotonic(); full = kernel.WindowIndex(*arrays); rebuild_seconds = time.monotonic()-tick
            # Existing references guarantee every owner is qualified, including own-ID exclusion.
            ix = np.r_[reference_witness, len(ri)+np.asarray([np.flatnonzero(qo[arrivals[:count]] == w)[0]
                for w in np.unique(qo[arrivals[:count]])], np.int64)]
            wz, wi, wo = full.z[ix], full.ids[ix], full.owner[ix]
            checks = []; tick = time.monotonic()
            for k in BUDGETS:
                got, _ = buffer.lookup(wz, wo, wi, k)
                rebuilt, _ = static_lookup(full, wz, wo, wi, k)
                expected = dense(full, wz, wo, wi, k)
                assert np.array_equal(got, expected) and np.array_equal(rebuilt, expected)
                assert not np.any(full.ids[got] == wi[:,None])
                checks.append(dict(k=k, existing_owner_witnesses=windows, arrived_owner_witnesses=len(ix)-windows,
                    witness_ids_sha256=array_sha(wi), full_dense_exact=True, own_id_absent=True,
                    output_positions_sha256=array_sha(got)))
            oracle_seconds = time.monotonic()-tick
            expected_hashes = {}

            def observe(strategy, k, batch, repeat):
                tick = time.monotonic()
                if strategy == 'buffered':
                    positions, candidates = buffer.lookup(qz[lookup[:batch]], qo[lookup[:batch]], qi[lookup[:batch]], k)
                else:
                    positions, candidates = static_lookup(full, qz[lookup[:batch]], qo[lookup[:batch]], qi[lookup[:batch]], k)
                seconds = time.monotonic()-tick
                digest = array_sha(positions); key = (k,batch)
                if key in expected_hashes: assert digest == expected_hashes[key]
                else: expected_hashes[key] = digest
                row = dict(arrivals=count, strategy=strategy, k=k, batch=batch, repeat=repeat,
                    seconds=seconds, candidates_mean=float(candidates.mean()), candidates_max=int(candidates.max()),
                    returned_arrival_neighbors=int(np.count_nonzero(positions >= len(ri))),
                    output_positions_sha256=digest)
                observations.append(row)
                return seconds

            pilot = observe('buffered',2000,512,0)
            forecast = 3*pilot*53+20
            remaining = 900-(time.monotonic()-start)
            admitted = forecast < remaining
            if admitted:
                for k in BUDGETS:
                    for batch in BATCHES:
                        for repeat in range(3):
                            order = ('buffered','rebuilt') if repeat % 2 == 0 else ('rebuilt','buffered')
                            for strategy in order:
                                if (strategy,k,batch,repeat) != ('buffered',2000,512,0):
                                    observe(strategy,k,batch,repeat)
            else:
                missing.append(dict(geometry=name, arrivals=count, reason='Ordered timing forecast exceeds remaining900s'));finish=False
            snapshots.append(dict(arrivals=count, appended=len(chunk), buffer_append_seconds=append_seconds,
                comparison_array_assembly_seconds=assembly_seconds, full_rebuild_seconds=rebuild_seconds,
                dense_oracle_seconds=oracle_seconds, oracle_checks=checks,
                buffer_payload_bytes=sum(a.nbytes for a in (buffer.z,buffer.ids,buffer.owner)),
                maximum_buffer_rows_per_owner=int(np.bincount(buffer.owner,minlength=windows).max()) if count else 0,
                timing_status='complete' if admitted else 'resource_limited',
                cost_gate=dict(pilot_seconds=pilot, remaining_seconds=remaining, forecast_remaining_seconds=forecast,
                    admitted=admitted, formula='3*actual buffered512queryB2000pilot*53 remaining observations+20; pilot counts')))
            old = count
            del full, arrays
            if not admitted: break
        assert hashes == [array_sha(a) for a in (rz, ri, ro, qz, qi, qo)]
        cells.append(dict(geometry=name, dimensions=3, windows=windows, base_references=len(ri),
            status='complete' if finish else 'partial', archive_load_seconds=load_seconds,
            base_build_seconds=base_build, snapshots=snapshots, observations=observations,
            exact_original_h28_coordinate_and_role_hashes=True,
            base_coordinate_sha256=hashes[0], all_source_coordinate_owner_id_arrays_unchanged=True,
            base_float64_coordinate_bytes=buffer.base.z.nbytes,
            base_sorted_ids_bytes=buffer.sorted_base_ids.nbytes,
            reference_owner_counts=np.bincount(ro,minlength=windows).tolist()))
        write(out/'live.json',dict(status='running',cells_completed=len(cells),updated_utc=now()))
    immutable(out/'updates.json', dict(status='complete', scientific_status='partial' if missing else 'complete',
        registration=bind(REG), dataset=ds, qualification=bind(QUAL), cells=cells, unavailable=missing,
        input_identity_seconds=identity_seconds, arrival_positions=arrivals.tolist(), lookup_positions=lookup.tolist(),
        arrival_ids_sha256=array_sha(qi[arrivals]), lookup_ids_sha256=array_sha(qi[lookup]),
        elapsed_seconds=time.monotonic()-start, process_peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
        scipy_version=scipy.__version__, numpy_version=np.__version__, completed_utc=now(),
        scope='One fixed1M base, up to512 existing calibration arrivals and512 disjoint calibration lookups per dataset;16/64 frozen3D charts. Exact coordinate lookup with own-ID exclusion; no source reranking, layout refit or moving old coordinates.',
        limitations='No new source-neighbor quality outcome, full-corpus update, large sustained buffer, deletion/replacement, disk durability, concurrent requests, application integration, index consolidation threshold or production-tail claim. Precomputed exact arrival coordinates exclude embedding/PCA/routing/insertion. Three ordered timings are not independent scientific replication. All full comparison tree copies and oracle work are charged; cumulative RSS is not the memory of an isolated serving strategy.',
        promotion='Not assessed'))


if __name__ == '__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
