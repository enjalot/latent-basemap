"""UNINSTALLED exact output-collision diagnostics, without map-quality gates.

Canonical source vectors distinguish repeated identical inputs from collisions
between distinct inputs. A hash accelerates grouping; every matching hash is
checked by exact vector equality, so hash collisions cannot change counts.
Caller owns source/role/map provenance, complete population and resource limits.
"""
from collections import OrderedDict
import hashlib
import time

import numpy as np


POLICY = dict(output_equality='Exact numeric equality of finite saved FP32 coordinates; +0 and -0 are equal.',
    source_equality='Exact numeric equality of complete canonical FP32 input vectors; +0 and -0 are equal. No family-based or tolerance-based replacement.',
    hash='SHA256 accelerates source grouping only; matching hashes are verified against canonical representative vectors, with explicit hash-collision buckets.',
    pair_count='distinct_source_collision_pairs counts unordered pairs of distinct source equivalence classes within each output group; it is not the multiplicity-weighted count of record pairs.',
    views='Raw coordinate collisions and, when membership is supplied, separate exact (chart ID, coordinate) address collisions. Cross-chart local coordinates are not a common physical frame.',
    interpretation='Deterministic descriptive diagnostics on the declared population, not an inference about unseen populations or a promotion gate.')


def canonical(values, count, dimension):
    x = np.asarray(values)
    if x.shape != (count, dimension) or x.dtype != np.float32 or not np.isfinite(x).all():
        raise ValueError('Complete finite canonical FP32 source vectors required')
    # Canonicalizing only signed zeros makes hashing match numeric equality.
    x = np.array(x, copy=True, order='C')
    x[x == 0] = 0.
    return x


def digest(value):
    return hashlib.sha256(memoryview(value).cast('B')).digest()


def _view(coordinates, reader, ids, membership, hash_vector):
    n, dimension = coordinates.shape
    keys = (ids, *(coordinates[:, i] for i in range(dimension-1, -1, -1)))
    if membership is not None:
        keys += (membership,)
    order = np.lexsort(keys)
    sorted_coordinates = coordinates[order]
    equal = np.all(sorted_coordinates[1:] == sorted_coordinates[:-1], axis=1)
    if membership is not None:
        equal &= membership[order[1:]] == membership[order[:-1]]
    starts = np.r_[0, np.flatnonzero(~equal)+1, n]
    sizes = np.diff(starts)
    duplicates = np.flatnonzero(sizes > 1)
    duplicate_sizes = sizes[duplicates].astype(np.int64)
    distinct_sources = np.empty(len(duplicates), np.int64)
    source_dimension = reader.shape[1]
    rows_read = 0
    representative_reads = 0
    verified_hash_matches = 0
    hash_collision_comparisons = 0
    # A fixed small vector cache bounds duplicate-source verification memory.
    cache = OrderedDict()
    for item, group in enumerate(duplicates):
        positions = order[starts[group]:starts[group+1]]
        representatives = {}
        distinct = 0
        for start in range(0, len(positions), 4096):
            selected = positions[start:start+4096]
            values = canonical(reader[selected], len(selected), source_dimension)
            rows_read += len(selected)
            for position, vector in zip(selected, values):
                key = hash_vector(vector)
                bucket = representatives.setdefault(key, [])
                found = False
                for representative in bucket:
                    if representative in cache:
                        expected = cache.pop(representative)
                        cache[representative] = expected
                    else:
                        expected = canonical(reader[np.asarray([representative], np.int64)], 1, source_dimension)[0]
                        representative_reads += 1
                        cache[representative] = expected.copy()
                        if len(cache) > 128:
                            cache.popitem(last=False)
                    if np.array_equal(vector, expected):
                        verified_hash_matches += 1
                        found = True
                        break
                    hash_collision_comparisons += 1
                if not found:
                    representative = int(position)
                    bucket.append(representative)
                    distinct += 1
                    cache[representative] = vector.copy()
                    if len(cache) > 128:
                        cache.popitem(last=False)
        distinct_sources[item] = distinct
        del representatives
    colliding = distinct_sources > 1
    return dict(total_rows=n, unique_output_addresses=len(sizes),
        duplicate_address_groups=len(duplicates), rows_in_duplicate_address_groups=int(duplicate_sizes.sum()),
        largest_address_group=int(sizes.max()),
        distinct_source_collision_groups=int(colliding.sum()),
        rows_in_distinct_source_collision_groups=int(duplicate_sizes[colliding].sum()),
        distinct_source_classes_in_collision_groups=int(distinct_sources[colliding].sum()),
        distinct_source_collision_pairs=sum(int(k)*(int(k)-1)//2 for k in distinct_sources[colliding]),
        groups_with_only_identical_source_inputs=int((distinct_sources == 1).sum()),
        duplicate_group_sizes=duplicate_sizes, duplicate_group_distinct_sources=distinct_sources,
        canonical_source_rows_read=rows_read, representative_source_rows_reread=representative_reads,
        verified_matching_source_hash_comparisons=verified_hash_matches,
        unequal_source_vectors_with_matching_hash_comparisons=hash_collision_comparisons,
        complete_source_dimension=source_dimension)


def profile(coordinates, reader, stable_ids, *, membership=None):
    """One complete ordered population, no sampling or dropped large group."""
    started = time.monotonic()
    x = np.asarray(coordinates)
    ids = np.asarray(stable_ids)
    if (x.ndim != 2 or not len(x) or x.shape[1] not in (2, 3, 32) or x.dtype != np.float32 or
            not np.isfinite(x).all() or len(reader) != len(x) or reader.shape[0] != len(x) or
            len(reader.shape) != 2 or reader.shape[1] < 1 or
            ids.shape != (len(x),) or ids.dtype.kind not in 'iu' or len(np.unique(ids)) != len(ids)):
        raise ValueError('Finite saved coordinates, canonical source reader and unique ordered IDs required')
    if membership is not None:
        membership = np.asarray(membership)
        if membership.shape != (len(x),) or membership.dtype.kind not in 'iu' or np.any(membership < 0):
            raise ValueError('One nonnegative integer address per source row required')
    result = dict(policy=dict(POLICY), raw_coordinates=_view(x, reader, ids, None, digest))
    result['display_addresses'] = None if membership is None else _view(x, reader, ids, membership, digest)
    result['elapsed_seconds'] = time.monotonic()-started
    result['cost_scope'] = 'Complete scans/sorts/source reads and exact matching-hash checks for both declared views; caller owns input loading, provenance validation, serialization and retained-array accounting.'
    return result


def qualify():
    """Small independent source-equality oracle, including forced hash ties."""
    values = np.zeros((8, 768), np.float32)
    values[:, 0] = [1, 1, 2, 3, 4, 4, 5, 6]
    values[1, 1] = -0.
    coordinates = np.asarray([[0,0],[0,-0.],[0,0],[1,1],[2,2],[2,2],[3,3],[4,4]], np.float32)
    ids = np.arange(8, dtype=np.int64)[::-1]
    member = np.asarray([0,0,1,0,0,0,1,1], np.int32)
    def oracle(charts):
        groups = []
        for row in range(len(values)):
            for group in groups:
                other = group[0]
                if np.array_equal(coordinates[row], coordinates[other]) and (charts is None or charts[row] == charts[other]):
                    group.append(row)
                    break
            else:
                groups.append([row])
        duplicate_sizes = []
        distinct = []
        for group in groups:
            if len(group) == 1:
                continue
            unique = []
            for row in group:
                if not any(np.array_equal(values[row], values[other]) for other in unique):
                    unique.append(row)
            duplicate_sizes.append(len(group));distinct.append(len(unique))
        return sorted(zip(duplicate_sizes, distinct))
    checks = []
    for charts in (None, member):
        for label, hash_vector in [('sha256', digest), ('forced_hash_collision', lambda _: b'constant')]:
            result = _view(coordinates, values, ids, charts, hash_vector)
            observed = sorted(zip(result['duplicate_group_sizes'].tolist(), result['duplicate_group_distinct_sources'].tolist()))
            if observed != oracle(charts):
                raise AssertionError('Source/output collision oracle differs')
            expected = 1 if charts is None else 0
            if result['distinct_source_collision_groups'] != expected:
                raise AssertionError('Raw/frame collision scope differs')
            checks.append(dict(view='raw' if charts is None else 'address', hash=label, matched=True))
    # The first representative is evicted after128 unique classes, then
    # repeated after4096. Reader reuses one mutable gather buffer; canonical
    # must own its block even when a representative reread overwrites it.
    n = 4100
    collapsed_values = np.zeros((n, 768), np.float32)
    collapsed_values[:4096, 0] = np.arange(4096)
    class ReusingReader:
        def __init__(self, values):
            self.values = values; self.shape = values.shape
            self.buffer = np.empty((4096, values.shape[1]), np.float32)
        def __len__(self):
            return len(self.values)
        def __getitem__(self, rows):
            chosen = self.values[rows]
            self.buffer[:len(chosen)] = chosen
            return self.buffer[:len(chosen)]
    collapsed = profile(np.zeros((n, 2), np.float32), ReusingReader(collapsed_values), np.arange(n, dtype=np.int64))
    result = collapsed['raw_coordinates']
    expected = dict(total_rows=n, unique_output_addresses=1, duplicate_address_groups=1,
        rows_in_duplicate_address_groups=n, largest_address_group=n, distinct_source_collision_groups=1,
        rows_in_distinct_source_collision_groups=n, distinct_source_classes_in_collision_groups=4096,
        distinct_source_collision_pairs=4096*4095//2, groups_with_only_identical_source_inputs=0,
        canonical_source_rows_read=n, representative_source_rows_reread=1,
        verified_matching_source_hash_comparisons=4, unequal_source_vectors_with_matching_hash_comparisons=0)
    if any(result[key] != value for key,value in expected.items()):
        raise AssertionError('Collapsed, chunked, evicted shared-buffer source oracle differs')
    if result['duplicate_group_sizes'].tolist()!=[n] or result['duplicate_group_distinct_sources'].tolist()!=[4096]:
        raise AssertionError('Collapsed output group identity differs')
    same = profile(np.zeros((n, 2), np.float32), ReusingReader(np.zeros_like(collapsed_values)), np.arange(n, dtype=np.int64))['raw_coordinates']
    if (same['distinct_source_collision_groups'] != 0 or same['distinct_source_collision_pairs'] != 0 or
        same['groups_with_only_identical_source_inputs'] != 1 or same['rows_in_duplicate_address_groups'] != n or
        same['largest_address_group'] != n or same['duplicate_group_distinct_sources'].tolist() != [1]):
        raise AssertionError('Collapsed identical-source scope differs')
    checks.append(dict(view='public_full_collapse', rows=n, source_classes=4096,
        cache_eviction=True, source_chunk_boundary=True, shared_reader_buffer=True, all_identical_case=True, matched=True))
    # Constant hash plus tail-buffer gathers makes representative rereads
    # overwrite an as-yet unprocessed source row unless canonical owns its
    # block.131 distinct vectors exercise eviction with a bounded scalar oracle.
    class TailReader(ReusingReader):
        def __getitem__(self, rows):
            chosen=self.values[rows]
            self.buffer[-len(chosen):]=chosen
            return self.buffer[-len(chosen):]
    tail_values=np.zeros((131,768),np.float32);tail_values[:,-1]=np.arange(131)
    tail=_view(np.zeros((131,2),np.float32),TailReader(tail_values),np.arange(131,dtype=np.int64),None,lambda _:b'constant')
    tail_expected=len({float(row[-1]) for row in tail_values})
    if (tail['duplicate_group_distinct_sources'].tolist()!=[tail_expected] or
        tail['distinct_source_collision_pairs']!=tail_expected*(tail_expected-1)//2 or
        tail['representative_source_rows_reread']<1 or tail['unequal_source_vectors_with_matching_hash_comparisons']!=131*130//2):
        raise AssertionError('Tail-buffer overwrite or constant-hash source oracle differs')
    checks.append(dict(view='shared_tail_buffer_mutation_witness',rows=131,source_classes=tail_expected,matched=True))
    public = profile(coordinates, values, ids, membership=member)
    for name,charts in [('raw_coordinates',None),('display_addresses',member)]:
        result=public[name]; groups=oracle(charts)
        if sorted(zip(result['duplicate_group_sizes'].tolist(),result['duplicate_group_distinct_sources'].tolist()))!=groups:
            raise AssertionError('Public raw/address source oracle differs')
        expected_groups=[(size,distinct) for size,distinct in groups if distinct>1]
        expected=dict(total_rows=8,unique_output_addresses=8-sum(size-1 for size,_ in groups),
            duplicate_address_groups=len(groups),rows_in_duplicate_address_groups=sum(size for size,_ in groups),
            largest_address_group=max([1]+[size for size,_ in groups]),distinct_source_collision_groups=len(expected_groups),
            rows_in_distinct_source_collision_groups=sum(size for size,_ in expected_groups),
            distinct_source_classes_in_collision_groups=sum(distinct for _,distinct in expected_groups),
            distinct_source_collision_pairs=sum(distinct*(distinct-1)//2 for _,distinct in expected_groups),
            groups_with_only_identical_source_inputs=sum(distinct==1 for _,distinct in groups))
        if any(result[key]!=value for key,value in expected.items()):raise AssertionError('Public scalar collision oracle differs')
    invalid=[dict(coordinates=coordinates.astype(np.float64)),dict(coordinates=np.empty((0,2),np.float32)),
        dict(coordinates=np.full_like(coordinates,np.nan)),dict(stable_ids=np.zeros(8,np.int64)),
        dict(stable_ids=ids.astype(np.float32)),dict(membership=np.full(8,-1,np.int32)),
        dict(membership=np.zeros(7,np.int32)),dict(membership=np.zeros(8,np.float32)),
        dict(reader=values[:7]),dict(reader=values.astype(np.float64))]
    for changed in invalid:
        arguments=dict(coordinates=coordinates,reader=values,stable_ids=ids,membership=member);arguments.update(changed)
        try:profile(**arguments)
        except ValueError:pass
        else:raise AssertionError('Public malformed collision input was accepted')
    checks.append(dict(view='public_validation', invalid_cases=len(invalid), matched=True))
    return dict(status='passed', checks=checks,
        scope='Deterministic source/output equivalence, signed-zero, forced-hash, full-collapse,4096-boundary,128-entry eviction, shared-buffer and public-input fixtures only; native real-role identity, full-population memory and costs remain unqualified.')
