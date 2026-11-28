"""Bounded query-family companions and equal-count random reference additions."""
import hashlib
import mmap
import os
from pathlib import Path
import time
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from threadpoolctl import threadpool_limits
from common import H, PRIOR, array_sha, guard, now, read, write, sha
from training_panels import contains, text_families, gather, KEYTYPE
from bounded_gather import stream
from validation_query_roles import capture_pool
import evaluation_panels as original

CAP = 16
ROOTS = {'jina-fineweb': '/data/chunks/fineweb-edu-sample-10BT-chunked-500/train',
         'jina-pile': '/data/chunks/pile-uncopyrighted-chunked-500/train',
         'minilm-wikipedia': '/data/chunks/wikipedia-en-chunked-120/train',
         'jina-fineweb-paired': '/data/chunks/fineweb-edu-sample-10BT-chunked-500/train',
         'qwen-fineweb-paired': '/data/chunks/fineweb-edu-sample-10BT-chunked-500/train'}


def priority(rows, seed):
    with np.errstate(over='ignore'):
        x = np.asarray(rows, np.uint64)^np.uint64(seed)
        x = x+np.uint64(0x9e3779b97f4a7c15)
        x = (x^(x >> np.uint64(30)))*np.uint64(0xbf58476d1ce4e5b9)
        x = (x^(x >> np.uint64(27)))*np.uint64(0x94d049bb133111eb)
        return x^(x >> np.uint64(31))


def fixture():
    rows = np.r_[np.arange(64, dtype=np.uint64), np.uint64(2**32-1)]
    mask = 2**64-1
    expected = []
    for row in rows:
        x = ((int(row)^202610182800)+0x9e3779b97f4a7c15)&mask
        x = ((x^(x >> 30))*0xbf58476d1ce4e5b9)&mask
        x = ((x^(x >> 27))*0x94d049bb133111eb)&mask
        expected.append((x^(x >> 31))&mask)
    np.testing.assert_array_equal(priority(rows, 202610182800), np.array(expected, np.uint64))
    candidate = np.arange(300, dtype=np.uint32)
    qids = (candidate % 3).astype(np.int32)
    collector = Collector(np.array([0, 1, 2], np.uint32), 202610182800)
    for begin in range(0, len(candidate), 23):
        collector.add(candidate[begin:begin+23], qids[begin:begin+23])
    selected, owner, counts = collector.finish()
    np.testing.assert_array_equal(counts, [99, 99, 99])
    for q in range(3):
        eligible = [int(x) for x in candidate if x % 3 == q and x != q]
        expected_rows = sorted(eligible, key=lambda x: (int(priority([x], 202610182800)[0]), x))[:16]
        np.testing.assert_array_equal(selected[owner == q], expected_rows)
    return {'status': 'passed', 'independent_scalar_priority_checks': len(rows),
            'streaming_priority_vs_complete_selection_families': 3, 'self_rows_excluded': True}


def bound(root, filename, bindings):
    r = read(root/'complete.json')
    assert sha(root/filename) == r['files'][filename]
    bindings[str(root/'complete.json')] = sha(root/'complete.json')
    bindings[str(root/filename)] = r['files'][filename]
    return np.load(root/filename)


def fresh(name, bindings):
    path = H/'validation-reserved-role-registry-v1.json'
    assert sha(path) == read(H/'family-context-intent-v1.json')['fresh_validation_registry_sha256']
    registry = read(path)
    assert registry['status'] == 'reserved_unopened_for_quality'
    bindings[str(path)] = sha(path)
    compatible = next(g for g in registry['compatible_corpus_groups'].values() if name in g)
    families, hashes = [], []
    for role in registry['roles']:
        if role['name'] in compatible:
            for field, hashfield in [('family_path', 'family_sha256'), ('vector_digest_path', 'vector_digest_sha256')]:
                assert sha(role[field]) == role[hashfield]
                bindings[role[field]] = role[hashfield]
            families.append(np.load(role['family_path']))
            hashes.append(np.load(role['vector_digest_path']))
    return np.unique(np.concatenate(families)), np.unique(np.concatenate(hashes))


class Collector:
    def __init__(self, query_rows, seed):
        self.query_rows, self.seed = query_rows, seed
        self.selected = [np.empty(0, np.uint32) for _ in query_rows]
        self.counts = np.zeros(len(query_rows), np.int64)

    def add(self, rows, qids):
        rows, qids = np.asarray(rows, np.uint32), np.asarray(qids, np.int32)
        valid = rows != self.query_rows[qids]
        rows, qids = rows[valid], qids[valid]
        for q in np.unique(qids):
            candidates = rows[qids == q]
            self.counts[q] += len(candidates)
            merged = np.r_[self.selected[q], candidates]
            assert len(np.unique(merged)) == len(merged)
            order = np.lexsort((merged, priority(merged, self.seed)))[:CAP]
            self.selected[q] = merged[order].astype(np.uint32)

    def finish(self):
        return (np.concatenate(self.selected),
                np.repeat(np.arange(len(self.query_rows), dtype=np.int32), [len(x) for x in self.selected]), self.counts)


def monet_metadata():
    root = PRIOR/'monet-identity-metadata-v1'
    return {key: np.load(root/file, mmap_mode='r') for key, file in
            [('family', 'cluster.u64.npy'), ('valid', 'cluster-valid.bool.npy'), ('idvalid', 'id-valid.bool.npy'),
             ('source', 'source.u8.npy'), ('prefix', 'id-prefix.u16.npy'), ('value', 'id-value.u64.npy')]}


def monet_allowed(meta, rows):
    keys = np.empty(len(rows), KEYTYPE)
    keys['prefix'], keys['value'] = meta['prefix'][rows], meta['value'][rows]
    valid = meta['valid'][rows] & meta['idvalid'][rows] & (meta['source'][rows] < 9)
    valid &= ~contains(meta['family'][rows], np.load(H/'training-panels-v1/monet-protected-families.u64.npy'))
    valid &= ~contains(keys, np.load(H/'training-panels-v1/monet-protected-identities.npy'))
    return valid


def companions_monet(qrows, qfamilies, seed, out):
    meta = monet_metadata()
    np.testing.assert_array_equal(meta['family'][qrows], qfamilies)
    order = np.argsort(qfamilies)
    keys = qfamilies[order]
    collector = Collector(qrows, seed)
    for begin in range(0, len(meta['family']), 1048576):
        guard()
        family = np.asarray(meta['family'][begin:begin+1048576])
        positions = np.searchsorted(keys, family)
        match = (positions < len(keys)) & (keys[np.minimum(positions, len(keys)-1)] == family)
        local = np.flatnonzero(match)
        rows = (begin+local).astype(np.uint32)
        good = monet_allowed(meta, rows)
        collector.add(rows[good], order[positions[local[good]]])
        for value in meta.values():
            value._mmap.madvise(mmap.MADV_DONTNEED)
        if begin % (8*1048576) == 0:
            write(out/'progress.json', {'status': 'family_metadata_scan', 'utc': now(), 'name': 'monet',
                                       'rows': min(begin+1048576, len(meta['family'])), 'total': len(meta['family'])})
    return (*collector.finish(), {'metadata_receipt_sha256': sha(PRIOR/'monet-identity-metadata-v1/summary.json'),
                                 'all_protected_identity_and_valid_source_rules_applied': True})


def companions_text(name, spec, qrows, qfamilies, seed, out):
    shards = spec['shards']
    starts = np.r_[0, np.cumsum([s['shape'][0] for s in shards])[:-1]]
    ends = starts+np.asarray([s['shape'][0] for s in shards])
    group = np.searchsorted(ends, qrows, side='right')
    wanted, fields = {}, {}
    # Resolve originalquery families to metadata values; no text or abstracts.
    for k in np.unique(group):
        path = Path(ROOTS[name])/(Path(shards[k]['path']).stem+'.parquet')
        f = pq.ParquetFile(path)
        field = 'url' if 'fineweb' in ROOTS[name] else 'id' if 'id' in f.schema_arrow.names else 'chunk_index'
        fields[k] = field
        qi = np.flatnonzero(group == k)
        local = qrows[qi]-starts[k]
        if field == 'chunk_index':
            ci = np.asarray(f.read(columns=[field]).column(field))
            assert ci[0] == 0 and np.all((ci[1:] == 0) | (ci[1:] == ci[:-1]+1))
            docs = np.cumsum(ci == 0)
            values = [f'{k}:{v}' for v in docs[local]]
        else:
            values = f.read(columns=[field]).column(field).take(local).to_pylist()
        for q, value in zip(qi, values):
            digest = hashlib.blake2b(str(value).encode(), digest_size=16).digest()
            assert digest == qfamilies[q].tobytes()
            wanted[(field, str(value))] = (value, int(q))
    assert len(wanted) == len(qrows)
    collector, receipts = Collector(qrows, seed), []
    for k, shard in enumerate(shards):
        guard()
        path = Path(ROOTS[name])/(Path(shard['path']).stem+'.parquet')
        f = pq.ParquetFile(path)
        assert f.metadata.num_rows >= shard['shape'][0]
        field = 'url' if 'fineweb' in ROOTS[name] else 'id' if 'id' in f.schema_arrow.names else 'chunk_index'
        column = f.read(columns=[field]).column(field).slice(0, shard['shape'][0])
        if field == 'chunk_index':
            ci = np.asarray(column)
            assert ci[0] == 0 and np.all((ci[1:] == 0) | (ci[1:] == ci[:-1]+1))
            docs = np.cumsum(ci == 0)
            selected_docs = {int(key.split(':')[1]): q for (kind, key), (_, q) in wanted.items()
                             if kind == field and key.startswith(str(k)+':')}
            local = np.flatnonzero(np.isin(docs, list(selected_docs)))
            qids = np.array([selected_docs[int(v)] for v in docs[local]], np.int32)
        else:
            values = [value for (kind, _), (value, q) in wanted.items() if kind == field]
            mask = pc.is_in(column, value_set=pa.array(values, type=column.type))
            local = np.flatnonzero(np.asarray(mask))
            actual = column.take(local).to_pylist()
            qids = np.array([wanted[(field, str(v))][1] for v in actual], np.int32)
        collector.add((starts[k]+local).astype(np.uint32), qids)
        st = path.stat()
        receipts.append({'path': str(path), 'bytes': st.st_size, 'mtime_ns': st.st_mtime_ns,
                         'rows_used': shard['shape'][0], 'field': field})
        write(out/'progress.json', {'status': 'family_metadata_scan', 'utc': now(), 'name': name,
                                   'shards_complete': k+1, 'shards_total': len(shards)})
    return (*collector.finish(), {'metadata': receipts, 'original_query_family_metadata_replayed': len(qrows)})


def remap_paired(rows, primary_spec, target_spec):
    if primary_spec == target_spec:
        return rows.copy()
    pends = np.cumsum([s['shape'][0] for s in primary_spec['shards']])
    pstarts = np.r_[0, pends[:-1]]
    tstarts = np.r_[0, np.cumsum([s['shape'][0] for s in target_spec['shards']])[:-1]]
    groups = np.searchsorted(pends, rows, side='right')
    result = np.empty(len(rows), np.uint32)
    for k in np.unique(groups):
        j = next(j for j, s in enumerate(target_spec['shards'])
                 if Path(s['path']).stem == Path(primary_spec['shards'][k]['path']).stem)
        assert primary_spec['shards'][k]['shape'][0] <= target_spec['shards'][j]['shape'][0]
        select = groups == k
        result[select] = tstarts[j]+rows[select]-pstarts[k]
    return result


def group(out, names, captured, seed):
    tick = time.monotonic()
    captured_names, specs, pool_rows, pool_family, extra = captured
    assert names == captured_names
    bindings, data = {}, {}
    for name, spec, pool in zip(names, specs, pool_rows):
        root = H/'evaluation-panels-v1'/name
        rr = read(root/'complete.json')
        qrows, qfamily = bound(root, 'query-rows.u32.npy', bindings), bound(root, 'query-family.npy', bindings)
        np.testing.assert_array_equal(pool[np.asarray(rr['chosen_priority_indices'])], qrows)
        np.testing.assert_array_equal(pool_family[np.asarray(rr['chosen_priority_indices'])], qfamily)
        v = read(H/'validation-query-roles-v1'/name/'complete.json')
        assert array_sha(pool_family) == v['candidate_family_array_sha256']
        assert array_sha(pool) == v['candidate_row_array_sha256']
        ff, fh = fresh(name, bindings)
        assert not contains(qfamily, ff).any(), 'developmentfamilies overlap protected fresh families'
        training = H/'training-panels-v1'/name
        tf = bound(training, 'family.npy', bindings)
        all_train_families = [tf]
        if (H/'million-support-roles-v1'/name/'complete.json').exists():
            all_train_families.append(bound(H/'million-support-roles-v1'/name, 'family.npy', bindings))
        assert not contains(qfamily, np.unique(tf)).any()
        data[name] = {'spec': spec, 'queries': qrows, 'family': qfamily, 'fresh_families': ff, 'fresh_hashes': fh,
                      'random_forbidden_family': np.unique(np.r_[pool_family, ff, *all_train_families]),
                      'references': bound(root, 'reference-rows.u32.npy', bindings),
                      'query_hashes': bound(root, 'query-vector-digest.v16.npy', bindings)}
        (out/name).mkdir()
    primary = names[-1] if names[-1] == 'qwen-fineweb-paired' else names[0]
    ps = data[primary]['spec']
    if primary.startswith('monet-'):
        candidates, owner, counts, metadata = companions_monet(data[primary]['queries'], data[primary]['family'], seed, out)
    else:
        candidates, owner, counts, metadata = companions_text(primary, ps, data[primary]['queries'], data[primary]['family'], seed, out)
    assert len(candidates) <= 32768
    # Candidatecompanion identity is fixed before any embedding/quality read.
    companion_staged, keep = {}, np.ones(len(candidates), bool)
    for name in names:
        rows = candidates.copy() if primary.startswith('monet-') else remap_paired(candidates, ps, data[name]['spec'])
        family = data[name]['family'][owner]
        actual_family = monet_metadata()['family'][rows] if primary.startswith('monet-') else text_families(data[name]['spec'], rows, ROOTS[name])[0]
        np.testing.assert_array_equal(actual_family, family)
        assert not np.intersect1d(rows, data[name]['queries']).size
        assert not np.intersect1d(rows, data[name]['references']).size
        temporary = out/name/'family.temporary.f32.npy'
        if len(rows):
            shard, hashes, norms, check = stream(data[name]['spec'], rows, temporary)
        else:
            np.save(temporary, np.empty((0, data[name]['spec']['dimensions'][0]), np.float32))
            shard, hashes, norms, check = np.empty(0, np.uint16), np.empty(0, 'V16'), [], {'empty': True}
        keep &= ~contains(hashes, data[name]['fresh_hashes'])
        companion_staged[name] = (rows, family, shard, hashes, norms, check, temporary)
    selected = np.flatnonzero(keep)
    n = len(selected)
    qowners = owner[selected]
    forbidden = np.unique(np.concatenate([data[name]['random_forbidden_family'] for name in names]))
    draw = np.random.default_rng(seed+100).choice(ps['rows'], size=min(ps['rows'], 4*n+65536), replace=False).astype(np.uint32)
    if primary.startswith('monet-'):
        meta = monet_metadata()
        family = np.asarray(meta['family'][draw])
        allowed = monet_allowed(meta, draw)
    else:
        family, _ = text_families(ps, draw, ROOTS[primary])
        allowed = np.ones(len(draw), bool)
    allowed &= ~contains(family, forbidden)
    for name in names:
        rows = draw if primary.startswith('monet-') else remap_paired(draw, ps, data[name]['spec'])
        allowed &= ~contains(rows, np.unique(data[name]['references']))
    random_positions = np.flatnonzero(allowed)[:n+4096]
    assert len(random_positions) >= n
    random_candidates, random_family = draw[random_positions], family[random_positions]
    random_staged, valid = {}, np.ones(len(random_candidates), bool)
    for name in names:
        rows = random_candidates.copy() if primary.startswith('monet-') else remap_paired(random_candidates, ps, data[name]['spec'])
        temporary = out/name/'random.temporary.f32.npy'
        if len(rows):
            shard, hashes, norms, check = stream(data[name]['spec'], rows, temporary)
        else:
            np.save(temporary, np.empty((0, data[name]['spec']['dimensions'][0]), np.float32))
            shard, hashes, norms, check = np.empty(0, np.uint16), np.empty(0, 'V16'), [], {'empty': True}
        valid &= ~contains(hashes, np.unique(np.r_[data[name]['fresh_hashes'], data[name]['query_hashes']]))
        random_staged[name] = (rows, random_family, shard, hashes, norms, check, temporary)
    pick = np.flatnonzero(valid)[:n]
    assert len(pick) == n
    records = []
    for name in names:
        folder = out/name
        arms = {}
        for arm, staged, positions in [('family', companion_staged[name], selected), ('random', random_staged[name], pick)]:
            rows, family, shard, hashes, norms, check, temporary = staged
            vectors = np.load(temporary, mmap_mode='r')
            target = folder/arm
            target.mkdir()
            arrays = {'source-rows.u32.npy': rows[positions], 'family.npy': family[positions],
                      'source-shard.u16.npy': shard[positions], 'vector-digest.v16.npy': hashes[positions],
                      'vectors.f32.npy': np.array(vectors[positions], copy=True)}
            if arm == 'family':
                arrays['query-owner.i32.npy'] = qowners
            for f, a in arrays.items():
                np.save(target/f, a)
            witness = np.unique(np.linspace(0, n-1, min(n, 64)).astype(int)) if n else np.empty(0, int)
            if n:
                replay, replay_shard, _ = gather(data[name]['spec'], arrays['source-rows.u32.npy'][witness])
                np.testing.assert_array_equal(arrays['vectors.f32.npy'][witness], replay)
                np.testing.assert_array_equal(arrays['source-shard.u16.npy'][witness], replay_shard)
                np.testing.assert_array_equal(arrays['vector-digest.v16.npy'][witness], original.digests(replay))
            assert not contains(arrays['family.npy'], data[name]['fresh_families']).any()
            assert not contains(arrays['vector-digest.v16.npy'], data[name]['fresh_hashes']).any()
            digest = sha(temporary)
            del vectors
            temporary.unlink()
            rr = {'status': 'complete', 'utc': now(), 'arm': arm, 'rows': n,
                  'current_query_vector_clone_rows': int(contains(arrays['vector-digest.v16.npy'], np.unique(data[name]['query_hashes'])).sum()),
                  'fresh_family_and_clone_overlap': 0, 'streaming': check, 'raw_norm_quantiles': norms,
                  'independent_source_replay_positions': witness.tolist(),
                  'removed_owned_temporary_sha256': digest, 'files': {p.name: sha(p) for p in target.glob('*.npy')}}
            write(target/'complete.json', rr)
            arms[arm] = sha(target/'complete.json')
        np.save(folder/'eligible-companion-count.i64.npy', counts)
        np.save(folder/'retained-companion-count.i32.npy', np.bincount(qowners, minlength=2048).astype(np.int32))
        result = {'status': 'complete', 'utc': now(), 'name': name, 'added_rows_each': n, 'arms': arms,
            'source': data[name]['spec'], 'current_role_receipt_sha256': sha(H/'evaluation-panels-v1'/name/'complete.json'),
            'metadata': metadata, 'bindings': bindings, 'canonical_priority_seed': seed,
            'candidate_companions_before_fresh_clone_filter': len(candidates), 'fresh_clone_companions_rejected_jointly': int((~keep).sum()),
            'random_priority_draw_rows': len(draw), 'random_eligible_candidates': int(allowed.sum()),
            'original_8192_query_pool_identity_replayed': True, 'map_quality_opened': False,
            'files': {p.name: sha(p) for p in folder.glob('*.npy')}, 'seconds_shared_group': time.monotonic()-tick}
        write(folder/'complete.json', result)
        records.append({'name': name, 'receipt_sha256': sha(folder/'complete.json')})
    if len(names) == 2:
        for arm in ['family', 'random']:
            np.testing.assert_array_equal(np.load(out/names[0]/arm/'family.npy'), np.load(out/names[1]/arm/'family.npy'))
            if primary.startswith('monet-'):
                np.testing.assert_array_equal(np.load(out/names[0]/arm/'source-rows.u32.npy'), np.load(out/names[1]/arm/'source-rows.u32.npy'))
            else:
                np.testing.assert_array_equal(remap_paired(np.load(out/primary/arm/'source-rows.u32.npy'), ps, data[names[0]]['spec']),
                                              np.load(out/names[0]/arm/'source-rows.u32.npy'))
    return records


def empty_openalex(out):
    name = 'openalex'
    folder = out/name
    folder.mkdir()
    role = H/'evaluation-panels-v1'/name
    source = read(H/'training-panels-v1'/name/'complete.json')['source']
    bindings = {}
    rows, family = bound(role, 'query-rows.u32.npy', bindings), bound(role, 'query-family.npy', bindings)
    np.testing.assert_array_equal(rows, family)
    fresh(name, bindings)
    arms = {}
    for arm in ['family', 'random']:
        target = folder/arm
        target.mkdir()
        arrays = {'source-rows.u32.npy': np.empty(0, np.uint32), 'family.npy': np.empty(0, family.dtype),
                  'source-shard.u16.npy': np.empty(0, np.uint16), 'vector-digest.v16.npy': np.empty(0, 'V16'),
                  'vectors.f32.npy': np.empty((0, 768), np.float32)}
        if arm == 'family':
            arrays['query-owner.i32.npy'] = np.empty(0, np.int32)
        for f, a in arrays.items():
            np.save(target/f, a)
        write(target/'complete.json', {'status': 'complete', 'utc': now(), 'arm': arm, 'rows': 0,
            'current_query_vector_clone_rows': 0, 'fresh_family_and_clone_overlap': 0,
            'files': {p.name: sha(p) for p in target.glob('*.npy')}})
        arms[arm] = sha(target/'complete.json')
    for f, dtype in [('eligible-companion-count.i64.npy', np.int64), ('retained-companion-count.i32.npy', np.int32)]:
        np.save(folder/f, np.zeros(2048, dtype))
    write(folder/'complete.json', {'status': 'complete', 'utc': now(), 'name': name, 'added_rows_each': 0,
        'arms': arms, 'source': source, 'bindings': bindings,
        'current_role_receipt_sha256': sha(role/'complete.json'),
        'files': {p.name: sha(p) for p in folder.glob('*.npy')}, 'map_quality_opened': False,
        'scope': 'Rowidentity family definition gives zero companions. Identity control, not evidence that OpenAlex lacks semantic duplicates.'})
    return [{'name': name, 'receipt_sha256': sha(folder/'complete.json')}]


def run():
    tick = time.monotonic()
    out = Path(os.environ['TRANSFER_OUT'])
    pa.set_cpu_count(2)
    pa.set_io_thread_count(2)
    write(out/'intent.json', read(H/'family-context-intent-v1.json'))
    write(out/'priority-qualification.json', fixture())
    tasks = [(['monet-clip512', 'monet-dino1536'], lambda: original.monet(out), 202610182800),
             (['jina-fineweb'], lambda: original.text_one(out, 'jina-fineweb', ROOTS['jina-fineweb'], 202610181503), 202610182803),
             (['jina-pile'], lambda: original.text_one(out, 'jina-pile', ROOTS['jina-pile'], 202610181504), 202610182804),
             (['minilm-wikipedia'], lambda: original.text_one(out, 'minilm-wikipedia', ROOTS['minilm-wikipedia'], 202610181505), 202610182805),
             (['jina-fineweb-paired', 'qwen-fineweb-paired'], lambda: original.paired_text(out), 202610182806)]
    records = empty_openalex(out)
    for names, callback, seed in tasks:
        guard()
        records.extend(group(out, names, capture_pool(callback), seed))
        write(out/'progress.json', {'status': 'family_context_roles', 'utc': now(), 'complete': len(records), 'total': 8})
        assert sum(p.stat().st_size for p in out.rglob('*') if p.is_file()) < 3*2**30
    write(out/'summary.json', {'status': 'complete', 'utc': now(), 'panels': records, 'seconds': time.monotonic()-tick,
        'map_quality_opened': False, 'fresh_query_vectors_read': False,
        'artifact_bytes': sum(p.stat().st_size for p in out.rglob('*') if p.is_file())})


if __name__ == '__main__':
    with threadpool_limits(limits=2):
        run()
