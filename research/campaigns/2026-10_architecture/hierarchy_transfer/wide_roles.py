"""Nested1M reference populations, retaining current query identities and fits."""
import mmap
import os
from pathlib import Path
import time
import numpy as np
from threadpoolctl import threadpool_limits
from common import H, OA, PRIOR, guard, read, write, sha, now, array_sha
from training_panels import gather, text_families, contains, KEYTYPE
from evaluation_panels import digests
from bounded_gather import stream

EXTRA = 786432
BUFFER = 16384


def checked_roles(name):
    folder = H/'evaluation-panels-v1'/name
    record = read(folder/'complete.json')
    for filename, digest in record['files'].items():
        guard()
        assert sha(folder/filename) == digest
    return folder, record


def save_group(out, names, rows, family, metadata):
    assert len(rows) >= EXTRA+BUFFER
    rows = np.asarray(rows[:EXTRA+BUFFER], np.uint32)
    family = family[:EXTRA+BUFFER]
    valid = np.ones(len(rows), bool)
    staged = []
    for name in names:
        guard()
        original, receipt = checked_roles(name)
        training = read(H/'training-panels-v1'/name/'complete.json')
        folder = out/name
        folder.mkdir()
        temporary = folder/'candidate-vectors.f32.npy'
        def progress(done, total):
            write(out/'progress.json', {'status': 'streaming_wide_candidate_vectors', 'utc': now(),
                                       'name': name, 'rows': done, 'total': total})
        shard, hashes, norms, stream_record = stream(training['source'], rows, temporary, progress)
        witness = np.unique(np.linspace(0, len(rows)-1, 64).astype(int))
        replay, replay_shard, _ = gather(training['source'], rows[witness])
        streamed = np.load(temporary, mmap_mode='r')
        np.testing.assert_array_equal(streamed[witness], replay)
        np.testing.assert_array_equal(shard[witness], replay_shard)
        np.testing.assert_array_equal(hashes[witness], digests(replay))
        del streamed, replay
        stream_record['actual_old_gather_bit_exact_witness_rows'] = witness.tolist()
        clone = contains(hashes, np.unique(np.load(original/'query-vector-digest.v16.npy')))
        valid &= ~clone
        staged.append((name, folder, original, receipt, training, shard, hashes, norms, int(clone.sum()), stream_record))
    chosen = np.flatnonzero(valid)[:EXTRA]
    assert len(chosen) == EXTRA, 'preregistered clonebuffer insufficient'
    records = []
    for name, folder, original, receipt, training, shard, hashes, norms, clones, stream_record in staged:
        guard()
        temporary = folder/'candidate-vectors.f32.npy'
        raw = np.load(temporary, mmap_mode='r')
        target = np.lib.format.open_memmap(folder/'extra-vectors.f32.npy', mode='w+', dtype=np.float32, shape=(EXTRA, raw.shape[1]))
        for begin in range(0, EXTRA, 8192):
            guard()
            target[begin:begin+8192] = raw[chosen[begin:begin+8192]]
            raw._mmap.madvise(mmap.MADV_DONTNEED)
            target.flush()
            target._mmap.madvise(mmap.MADV_DONTNEED)
        target.flush()
        del target, raw
        temporary.unlink()  # Owned, unneeded staging copy only.
        selected = rows[chosen]
        oldrows = np.load(original/'reference-rows.u32.npy')
        queryrows = np.load(original/'query-rows.u32.npy')
        trainrows = np.load(H/'training-panels-v1'/name/'source-rows.u32.npy')
        assert len(np.unique(selected)) == EXTRA
        assert not np.intersect1d(selected, np.r_[oldrows, queryrows, trainrows]).size
        assert not contains(family[chosen], np.unique(np.load(original/'query-family.npy'))).any()
        for filename, value in [('extra-rows.u32.npy', selected), ('extra-family.npy', family[chosen]),
                                ('extra-shard.u16.npy', shard[chosen]), ('extra-vector-digest.v16.npy', hashes[chosen]),
                                ('priority-selected-positions.i32.npy', chosen.astype(np.int32))]:
            np.save(folder/filename, value)
        if (H/'training-panels-v1'/name/'family.npy').exists():
            assert not contains(family[chosen], np.unique(np.load(H/'training-panels-v1'/name/'family.npy'))).any()
        witness = np.unique(np.linspace(0, EXTRA-1, 32).astype(int))
        replay, _, _ = gather(training['source'], selected[witness])
        np.testing.assert_array_equal(replay, np.load(folder/'extra-vectors.f32.npy', mmap_mode='r')[witness])
        record = {'status': 'complete', 'utc': now(), 'name': name, 'old_reference_rows': 262144,
                  'extra_reference_rows': EXTRA, 'total_reference_rows': 1048576, 'queries': 2048,
                  'own_query_clone_rejections': clones, 'joint_clone_rejections': int((~valid).sum()),
                  'original_role_receipt_sha256': sha(original/'complete.json'),
                  'training_receipt_sha256': sha(H/'training-panels-v1'/name/'complete.json'),
                  'raw_norm_quantiles': norms, 'extra_source_witness_rows': witness.tolist(), 'metadata': metadata,
                  'bounded_streaming_qualification': stream_record,
                  'files': {p.name: sha(p) for p in folder.glob('*.npy')},
                  'scope': 'Extraeligiblecandidatepoints only; oldreferenceprefix/currentqueries andallmapsunchanged. No mapquality opened.'}
        write(folder/'complete.json', record)
        records.append(record)
        write(out/'progress.json', {'status': 'wide_roles_complete', 'utc': now(), 'name': name})
    return records


def monet(out):
    names = ['monet-clip512', 'monet-dino1536']
    train = H/'training-panels-v1'
    meta = PRIOR/'monet-identity-metadata-v1'
    cluster = np.load(meta/'cluster.u64.npy', mmap_mode='r')
    valid = np.load(meta/'cluster-valid.bool.npy', mmap_mode='r')
    idvalid = np.load(meta/'id-valid.bool.npy', mmap_mode='r')
    source = np.load(meta/'source.u8.npy', mmap_mode='r')
    prefix = np.load(meta/'id-prefix.u16.npy', mmap_mode='r')
    value = np.load(meta/'id-value.u64.npy', mmap_mode='r')
    def keys(ids):
        result = np.empty(len(ids), KEYTYPE)
        result['prefix'], result['value'] = prefix[ids], value[ids]
        return result
    forbidden_family = np.load(train/'monet-protected-families.u64.npy')
    forbidden_keys = np.load(train/'monet-protected-identities.npy')
    train_rows = np.load(train/names[0]/'source-rows.u32.npy')
    train_family = np.unique(cluster[train_rows])
    def eligible(candidate):
        allowed = valid[candidate] & idvalid[candidate] & (source[candidate] < 9)
        allowed &= ~contains(cluster[candidate], forbidden_family) & ~contains(keys(candidate), forbidden_keys)
        allowed &= ~contains(cluster[candidate], train_family)
        return allowed
    initial = np.random.default_rng(202610181501).choice(len(cluster), size=2000000, replace=False).astype(np.uint32)
    pool = initial[eligible(initial)]
    native = np.unique(np.r_[np.load('/data2/monet/random-clip-4m/pool_pos.npy'), np.load('/data2/monet/random-dino-12m/full_pos.npy')])
    native_family = np.unique(cluster[native][valid[native]])
    qpool = pool[~contains(cluster[pool], native_family)]
    _, first = np.unique(cluster[qpool], return_index=True)
    qpool = qpool[np.sort(first)][:8192]
    original, receipt = checked_roles(names[0])
    np.testing.assert_array_equal(qpool[receipt['chosen_priority_indices']], np.load(original/'query-rows.u32.npy'))
    original2, _ = checked_roles(names[1])
    np.testing.assert_array_equal(np.load(original/'reference-rows.u32.npy'), np.load(original2/'reference-rows.u32.npy'))
    candidate = np.random.default_rng(202610182001).choice(len(cluster), size=3000000, replace=False).astype(np.uint32)
    allowed = eligible(candidate)
    allowed &= ~contains(cluster[candidate], np.unique(cluster[qpool]))
    allowed &= ~contains(candidate, np.unique(np.load(original/'reference-rows.u32.npy')))
    candidate = candidate[allowed]
    metadata = {'seed': 202610182001, 'priority_draw': 3000000, 'eligible_priority_rows': len(candidate),
                'original_candidate_query_pool_replayed': True, 'candidate_query_family_sha256': array_sha(cluster[qpool]),
                'prior_protected_families_and_identities_excluded': True, 'paired_same_referenceIDs': True}
    return save_group(out, names, candidate, cluster[candidate], metadata)


def openalex(out):
    universe = np.load(OA/'qualified-selection/pool_store_rows.u32.npy', mmap_mode='r')
    old = read(PRIOR/'openalex-confirmation-roles-v1/summary.json')
    excluded = [np.asarray(universe[:12000000])]
    for item in old['exclusions']:
        excluded.append(np.load(item['path']))
    excluded.append(np.load(PRIOR/'openalex-confirmation-roles-v1/query_store_rows.u32.npy'))
    forbidden = np.unique(np.concatenate(excluded))
    initial = np.random.default_rng(202610181502).choice(np.asarray(universe), size=700000, replace=False)
    qpool = initial[~contains(initial, forbidden)][:8192]
    original, receipt = checked_roles('openalex')
    np.testing.assert_array_equal(qpool[receipt['chosen_priority_indices']], np.load(original/'query-rows.u32.npy'))
    training = np.load(H/'training-panels-v1/openalex/source-rows.u32.npy')
    oldrefs = np.load(original/'reference-rows.u32.npy')
    candidate = np.random.default_rng(202610182002).choice(np.asarray(universe), size=2000000, replace=False).astype(np.uint32)
    candidate = candidate[~contains(candidate, np.unique(np.r_[qpool, training, oldrefs]))]
    metadata = {'seed': 202610182002, 'priority_draw': 2000000, 'eligible_priority_rows': len(candidate),
                'original_candidate_query_pool_replayed': True, 'candidate_query_rows_sha256': array_sha(qpool),
                'qualified_unique_vector_families': True,
                'scope': 'Retainsinitialreferenceeligibility; notthestrongincumbenttraining-disjointintersection.'}
    return save_group(out, ['openalex'], candidate, candidate, metadata)


def jina(out):
    name = 'jina-fineweb'
    training = read(H/'training-panels-v1'/name/'complete.json')
    spec = training['source']
    chunks = '/data/chunks/fineweb-edu-sample-10BT-chunked-500/train'
    train_family = np.unique(np.load(H/'training-panels-v1'/name/'family.npy'))
    initial = np.random.default_rng(202610181503).choice(spec['rows'], size=min(spec['rows'], 900000), replace=False).astype(np.uint32)
    family, _ = text_families(spec, initial, chunks)
    allowed = ~contains(family, train_family)
    pool, families = initial[allowed], family[allowed]
    _, first = np.unique(families, return_index=True)
    qi = np.sort(first)[:8192]
    qpool, qfamily = pool[qi], families[qi]
    original, receipt = checked_roles(name)
    np.testing.assert_array_equal(qpool[receipt['chosen_priority_indices']], np.load(original/'query-rows.u32.npy'))
    candidate = np.random.default_rng(202610182003).choice(spec['rows'], size=3000000, replace=False).astype(np.uint32)
    cf, metadata = text_families(spec, candidate, chunks)
    allowed = ~contains(cf, np.unique(np.r_[train_family, qfamily]))
    allowed &= ~contains(candidate, np.unique(np.load(original/'reference-rows.u32.npy')))
    candidate, cf = candidate[allowed], cf[allowed]
    return save_group(out, [name], candidate, cf,
        {'seed': 202610182003, 'priority_draw': 3000000, 'eligible_priority_rows': len(candidate),
         'original_candidate_query_pool_replayed': True, 'candidate_query_families_sha256': array_sha(qfamily),
         'family_metadata': metadata, 'training_family_exclusion': True})


def run():
    tick = time.monotonic()
    out = Path(os.environ['TRANSFER_OUT'])
    write(out/'intent.json', read(H/'wide-reference-intent-v1.json'))
    records = monet(out)+openalex(out)+jina(out)
    write(out/'summary.json', {'status': 'complete', 'utc': now(), 'seconds': time.monotonic()-tick,
          'panels': [{'name': x['name'], 'receipt_sha256': sha(out/x['name']/'complete.json')} for x in records],
          'old_reference_rows': 262144, 'extra_reference_rows': EXTRA, 'total_reference_rows': 1048576,
          'queries_unchanged': 2048, 'map_quality_scored': False})


if __name__ == '__main__':
    with threadpool_limits(limits=2):
        run()
