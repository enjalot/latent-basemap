"""Nested 1M training roles, with compact provenance and protected query families."""
import os
from pathlib import Path
import time
import numpy as np
from threadpoolctl import threadpool_limits

from common import H, OA, PRIOR, guard, now, read, write, sha
from training_panels import contains, text_families, gather, KEYTYPE
from evaluation_panels import digests
from bounded_gather import stream

N = 1048576
PREFIX = 262144
EXTRA = N-PREFIX
BUFFER = 65536
PANELS = ['monet-clip512', 'monet-dino1536', 'openalex', 'jina-fineweb']


def load_bound(folder, filename, bindings):
    folder = Path(folder)
    r = read(folder/'complete.json')
    assert r['status'] == 'complete'
    path = folder/filename
    digest = sha(path)
    assert digest == r['files'][filename]
    bindings[str(folder/'complete.json')] = sha(folder/'complete.json')
    bindings[str(path)] = digest
    return np.load(path)


def exclusions(name):
    bindings = {}
    train, roles, wide = H/'training-panels-v1'/name, H/'evaluation-panels-v1'/name, H/'wide-roles-v2'/name
    prefix = load_bound(train, 'source-rows.u32.npy', bindings)
    family_file = 'source-rows.u32.npy' if name == 'openalex' else 'family.npy'
    prefix_family = load_bound(train, family_file, bindings)
    prefix_hash = load_bound(train, 'vector-digest.v16.npy', bindings)
    forbidden_rows = np.unique(np.r_[prefix, load_bound(roles, 'reference-rows.u32.npy', bindings),
                                     load_bound(roles, 'query-rows.u32.npy', bindings),
                                     load_bound(wide, 'extra-rows.u32.npy', bindings)])
    forbidden_family = [load_bound(roles, 'reference-family.npy', bindings),
                        load_bound(roles, 'query-family.npy', bindings),
                        load_bound(wide, 'extra-family.npy', bindings)]
    query_hashes = [load_bound(roles, 'query-vector-digest.v16.npy', bindings)]
    registry_path = H/'validation-reserved-role-registry-v1.json'
    intent = read(H/'million-support-intent-v1.json')
    assert sha(registry_path) == intent['fresh_validation_registry_sha256']
    bindings[str(registry_path)] = sha(registry_path)
    registry = read(registry_path)
    assert registry['status'] == 'reserved_unopened_for_quality'
    compatible = next(g for g in registry['compatible_corpus_groups'].values() if name in g)
    fresh_checks = []
    for role in registry['roles']:
        if role['name'] not in compatible:
            continue
        for field, hashfield in [('family_path', 'family_sha256'), ('vector_digest_path', 'vector_digest_sha256')]:
            assert sha(role[field]) == role[hashfield]
            bindings[role[field]] = role[hashfield]
        family, hashed = np.load(role['family_path']), np.load(role['vector_digest_path'])
        assert not np.intersect1d(prefix_family, family).size
        assert not np.intersect1d(prefix_hash, hashed).size
        forbidden_family.append(family)
        query_hashes.append(hashed)
        fresh_checks.append({'representation': role['name'], 'reserved_queries': len(family),
                             'prefix_family_overlap': 0, 'prefix_vector_clone_overlap': 0})
    forbidden_family = np.unique(np.concatenate(forbidden_family))
    query_hashes = np.unique(np.concatenate(query_hashes))
    assert len(prefix) == len(np.unique(prefix)) == PREFIX
    assert not contains(prefix_family, forbidden_family).any()
    assert not contains(prefix_hash, query_hashes).any()
    return {'rows': forbidden_rows, 'families': forbidden_family, 'query_hashes': query_hashes,
            'prefix': prefix, 'prefix_family': prefix_family, 'prefix_hash': prefix_hash,
            'fresh_checks': fresh_checks, 'bindings': bindings}


def candidates(names, ex):
    name = names[0]
    intent = read(H/'million-support-intent-v1.json')
    policy = intent['draws'][name]
    forbidden_rows = np.unique(np.concatenate([e['rows'] for e in ex]))
    forbidden_family = np.unique(np.concatenate([e['families'] for e in ex]))
    rng = np.random.default_rng(policy['seed'])
    bindings = {}
    if name.startswith('monet-'):
        meta = PRIOR/'monet-identity-metadata-v1'
        arrays = {k: np.load(meta/f, mmap_mode='r') for k, f in
                  [('cluster', 'cluster.u64.npy'), ('valid', 'cluster-valid.bool.npy'),
                   ('idvalid', 'id-valid.bool.npy'), ('source', 'source.u8.npy'),
                   ('prefix', 'id-prefix.u16.npy'), ('value', 'id-value.u64.npy')]}
        rows = rng.choice(len(arrays['cluster']), size=policy['candidate_rows'], replace=False).astype(np.uint32)
        families = np.asarray(arrays['cluster'][rows])
        keys = np.empty(len(rows), KEYTYPE)
        keys['prefix'], keys['value'] = arrays['prefix'][rows], arrays['value'][rows]
        protected = H/'training-panels-v1'
        protected_family = np.load(protected/'monet-protected-families.u64.npy')
        protected_identity = np.load(protected/'monet-protected-identities.npy')
        for p in [meta/'summary.json', protected/'summary.json', protected/'monet-protected-families.u64.npy', protected/'monet-protected-identities.npy']:
            bindings[str(p)] = sha(p)
        allowed = arrays['valid'][rows] & arrays['idvalid'][rows] & (arrays['source'][rows] < 9)
        allowed &= ~contains(families, protected_family) & ~contains(keys, protected_identity)
        metadata = {'prior_protected_families_and_document_identities_excluded': True,
                    'metadata_access': 'Same read-only identity arrays and summary provenance as original training-role build.'}
    elif name == 'openalex':
        universe_path = OA/'qualified-selection/pool_store_rows.u32.npy'
        universe = np.load(universe_path, mmap_mode='r')
        rows = rng.choice(np.asarray(universe[:12000000]), size=policy['candidate_rows'], replace=False).astype(np.uint32)
        families = rows.copy()
        allowed = np.ones(len(rows), bool)
        bindings[str(OA/'qualified-selection/complete.json')] = sha(OA/'qualified-selection/complete.json')
        metadata = {'universe': 'Same first12M qualified training reservoir as original262K; rows are qualified unique-vector identities.',
                    'minimum_store_row': int(rows.min())}
        assert rows.min() >= 260000
    else:
        training = read(H/'training-panels-v1'/name/'complete.json')
        rows = rng.choice(training['source']['rows'], size=policy['candidate_rows'], replace=False).astype(np.uint32)
        families, inputs = text_families(training['source'], rows, '/data/chunks/fineweb-edu-sample-10BT-chunked-500/train')
        allowed = np.ones(len(rows), bool)
        metadata = {'family_metadata': inputs}
    allowed &= ~contains(rows, forbidden_rows) & ~contains(families, forbidden_family)
    positions = np.flatnonzero(allowed)
    assert len(positions) >= EXTRA+BUFFER, ('insufficient registered priority draw', name, len(positions))
    selected = positions[:EXTRA+BUFFER]
    return rows[selected], families[selected], {'seed': policy['seed'], 'priority_draw_rows': len(rows),
            'eligible_priority_rows': len(positions), 'candidate_buffer_rows': BUFFER,
            'priority_positions': selected, 'bindings': bindings, **metadata}


def save_group(out, names):
    ex = [exclusions(n) for n in names]
    rows, family, metadata = candidates(names, ex)
    valid = np.ones(len(rows), bool)
    staged = []
    for name, exclusions_ in zip(names, ex):
        guard()
        folder = out/name
        folder.mkdir()
        training = read(H/'training-panels-v1'/name/'complete.json')
        temporary = folder/'candidate-vectors.f32.npy'
        def progress(done, total):
            allocated = sum(p.stat().st_blocks*512 for p in out.rglob('*') if p.is_file())
            assert allocated < 6*2**30, 'registered role staging cap'
            write(out/'progress.json', {'status': 'million_support_role_vectors', 'utc': now(), 'name': name,
                                       'rows': done, 'total': total})
        shard, hashes, norms, streaming = stream(training['source'], rows, temporary, progress)
        witnesses = np.unique(np.linspace(0, len(rows)-1, 64).astype(int))
        replay, replay_shard, _ = gather(training['source'], rows[witnesses])
        raw = np.load(temporary, mmap_mode='r')
        np.testing.assert_array_equal(raw[witnesses], replay)
        np.testing.assert_array_equal(shard[witnesses], replay_shard)
        np.testing.assert_array_equal(hashes[witnesses], digests(replay))
        temporary_sha256 = sha(temporary)
        del raw, replay
        clone = contains(hashes, exclusions_['query_hashes'])
        valid &= ~clone
        # Every candidate digest and replay result has been retained in memory;
        # the source worker regenerates selected rows and checks every digest.
        temporary.unlink()
        staged.append((name, folder, exclusions_, training, shard, hashes, norms, streaming, int(clone.sum()), temporary_sha256))
    chosen = np.flatnonzero(valid)[:EXTRA]
    assert len(chosen) == EXTRA, 'registered joint clone buffer insufficient'
    records = []
    for name, folder, exclusions_, training, shard, hashes, norms, streaming, clones, temporary_sha in staged:
        final_rows = np.r_[exclusions_['prefix'], rows[chosen]].astype(np.uint32)
        final_family = np.r_[exclusions_['prefix_family'], family[chosen]]
        final_hash = np.r_[exclusions_['prefix_hash'], hashes[chosen]]
        prefix_shard = load_bound(H/'training-panels-v1'/name, 'source-shard.u16.npy', exclusions_['bindings'])
        final_shard = np.r_[prefix_shard, shard[chosen]].astype(np.uint16)
        assert len(final_rows) == len(np.unique(final_rows)) == N
        assert not contains(final_family, exclusions_['families']).any()
        assert not contains(final_hash, exclusions_['query_hashes']).any()
        np.testing.assert_array_equal(final_rows[:PREFIX], exclusions_['prefix'])
        for filename, values in [('source-rows.u32.npy', final_rows), ('family.npy', final_family),
                                 ('vector-digest.v16.npy', final_hash), ('source-shard.u16.npy', final_shard),
                                 ('extra-candidate-priority.i32.npy', metadata['priority_positions'][chosen].astype(np.int32))]:
            np.save(folder/filename, values)
        record = {'status': 'complete', 'utc': now(), 'name': name, 'rows': N, 'nested_prefix_rows': PREFIX,
            'dimension': training['dim'], 'source': training['source'],
            'training_receipt_sha256': sha(H/'training-panels-v1'/name/'complete.json'),
            'fresh_family_exclusion_checks': exclusions_['fresh_checks'],
            'bindings': {**exclusions_['bindings'], **metadata['bindings']},
            'draw': {k: v for k, v in metadata.items() if k not in ['priority_positions', 'bindings']},
            'query_clone_rejections': clones, 'joint_query_clone_rejections': int((~valid).sum()),
            'raw_candidate_norm_quantiles': norms, 'streaming': streaming, 'actual_source_replay_rows': witnesses.tolist(),
            'removed_owned_temporary_vector_sha256': temporary_sha,
            'normalized_vectors_retained': False, 'rehydration': 'bounded_gather.stream(source,source-rows); compare every vector-digest and the exact original262K vector prefix before graph/fit preprocessing.',
            'duplicate_training_vector_rows': int(N-len(np.unique(final_hash))),
            'files': {p.name: sha(p) for p in folder.glob('*.npy')},
            'scope': 'Nested training roles only. Current own query/reference families and all compatible fresh reserved families excluded. Duplicate training vectors remain a measured corpus property; no fresh vector arrays, truth or map outcomes opened.'}
        write(folder/'complete.json', record)
        records.append({'name': name, 'receipt_sha256': sha(folder/'complete.json')})
    if len(names) == 2:
        for filename in ['source-rows.u32.npy', 'family.npy']:
            assert sha(out/names[0]/filename) == sha(out/names[1]/filename)
    return records


def run():
    tick = time.monotonic()
    out = Path(os.environ['TRANSFER_OUT'])
    write(out/'intent.json', read(H/'million-support-intent-v1.json'))
    records = []
    for names in [PANELS[:2], [PANELS[2]], [PANELS[3]]]:
        records.extend(save_group(out, names))
    allocated = sum(p.stat().st_blocks*512 for p in out.rglob('*') if p.is_file())
    assert allocated < .25*2**30
    write(out/'summary.json', {'status': 'complete', 'utc': now(), 'seconds': time.monotonic()-tick,
          'panels': records, 'rows_each': N, 'nested_prefix_rows': PREFIX, 'allocated_bytes': allocated,
          'heldout_quality_computed': False, 'fresh_query_vectors_read': False})


if __name__ == '__main__':
    with threadpool_limits(limits=2):
        run()
