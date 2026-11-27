"""Manager replay of recovered token streams and the complete additive union.

Uses different Arrow batch boundaries and no bridge/recovery implementation.
Does not open embeddings, allocate roles, or infer document absence.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

ROOT = Path('/data2/latent-basemap-research/benchmark-20261019')


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def bind(path):
    return {'path': str(Path(path).resolve()), 'sha256': sha(path)}


def read_bound(item):
    assert sha(item['path']) == item['sha256'], item['path']
    return json.loads(Path(item['path']).read_text())


def review(output):
    recovery_path = ROOT / 'datasets/jina-multilingual/identity/shared-prior-pile-targeted-recovery-v3/receipt.json'
    reuse_path = ROOT / 'reports/jina-v6-pile-bridge-reuse-after-family-repair-v2.json'
    union_path = ROOT / 'datasets/minilm-mix/identity/shared-text-protection-union-v5c/shared-text-protection-union-v5-receipt.json'
    recovery = read_bound({'path': str(recovery_path), 'sha256': '6565ca73a0e16dc1549f0a3282ab4b95ab706dccad057d70a779f500042cf1d0'})
    reuse = read_bound({'path': str(reuse_path), 'sha256': 'b19b1ee331fbd2cfc907ad80efc9e26285daa8df31d4aadca6b1125ff3d89e99'})
    union = read_bound({'path': str(union_path), 'sha256': '272dd5d55ab1f5acb80b10a223a67f609af6f0902325522a5a977e0171e6e1e6'})
    v6 = read_bound(recovery['v6_receipt'])
    sources = read_bound(recovery['minilm_family_receipt'])
    descriptors = read_bound(recovery['target_descriptors'])
    assert reuse['v6_receipt'] == recovery['v6_receipt']
    assert reuse['minilm_family_receipt'] == recovery['minilm_family_receipt']
    assert reuse['run_counts'] == {'total': 18785, 'valid_complete': 18783,
                                  'invalid_reconstructed_pending_recovery': 2,
                                  'valid_with_exact_minilm_matches': 15627}
    assert reuse['covered_pile_source_rows'] == reuse['protected_pile_source_rows'] == 21562
    targets = {x['run_id']: x for x in descriptors['target_runs']}
    invalid = {x['run_id'] for x in reuse['runs'] if not x['jina_reconstruction_valid'] or not x['complete_document_boundary']}
    assert invalid == set(targets) == {x['run_id'] for x in recovery['corrected_jina_target_runs']}
    assert all(x['corrected_key_equals_old'] and x['token_stream_sha256']
               for x in reuse['runs'] if x['run_id'] not in invalid)
    old_keys = {bytes.fromhex(m['family_key_hex']) for x in v6['families']
                if x['run_id'] not in invalid for m in x['minilm_exact_document_matches']}
    old_binding = reuse['v6_minilm_match_key_set']
    assert sha(old_binding['path']) == old_binding['sha256']
    assert old_keys == set(map(bytes, np.load(old_binding['path'], allow_pickle=False)))
    assert len(old_keys) == 17601

    pile = {s['parquet_path']: s for s in sources['sources'] if s['corpus'] == 'pile'}
    scan = recovery['minilm_metadata_scan']
    assert len(pile) == len(scan['files']) == 177
    assert {s['path']: s['rows'] for s in scan['files']} == {p: s['parquet_rows'] for p, s in pile.items()}
    assert sum(s['rows'] for s in scan['files']) == 227613720
    assert scan['discontinuous_runs'] == scan['orphan_continuation_rows'] == scan['truncated_full_tail_runs'] == 0
    for record in scan['files']:
        p = Path(record['path']); s = pile[str(p)]; st = p.stat()
        assert (st.st_size, st.st_mtime_ns, st.st_ino) == (s['parquet_bytes'], s['parquet_mtime_ns'], s['parquet_inode'])
        pf = pq.ParquetFile(p)
        digest = hashlib.sha256(json.dumps(pf.metadata.to_dict(), sort_keys=True, separators=(',', ':'), default=str).encode()).hexdigest()
        assert digest == record['metadata_sha256'] == s['parquet_metadata_sha256']

    family_binding = sources['family_sidecar']
    assert sha(family_binding['path']) == family_binding['sha256']
    families = np.load(family_binding['path'], mmap_mode='r', allow_pickle=False)
    matched = []
    candidates = recovery['minilm_token_candidate_reads']
    assert len(candidates) == scan['candidate_runs_found'] == 24
    for candidate in candidates:
        p = Path(candidate['path']); s = pile[str(p)]
        left, right = int(candidate['local_start']), int(candidate['local_stop'])
        assert candidate['global_start'] == int(s['global_start']) + left
        pf = pq.ParquetFile(p)
        hasher = hashlib.sha256(); previous = None; tokens_count = 0; row_count = 0
        cursor = 0; next_index = None
        for rg in range(pf.metadata.num_row_groups):
            end = cursor + pf.metadata.row_group(rg).num_rows
            if left < end and right >= cursor:
                pos = cursor
                for batch in pf.iter_batches(batch_size=4093, row_groups=[rg], columns=['chunk_index', 'chunk_token_count', 'chunk_tokens'], use_threads=False):
                    l, r = max(left, pos), min(right, pos + batch.num_rows)
                    for j in range(l-pos, r-pos):
                        ix = batch.column(0)[j].as_py(); n = batch.column(1)[j].as_py(); ts = batch.column(2)[j].as_py()
                        assert ix == row_count and len(ts) == n and 0 < n <= 120
                        if previous is not None:
                            assert len(previous) == 120 and ts[:12] == previous[-12:]
                        fresh = ts if previous is None else ts[12:]
                        hasher.update(np.asarray(fresh, dtype='<i8').tobytes())
                        tokens_count += len(fresh); row_count += 1; previous = ts
                    if pos <= right < pos + batch.num_rows:
                        next_index = batch.column(0)[right-pos].as_py()
                    pos += batch.num_rows
            cursor = end
        assert row_count == right-left == candidate['actual_rows']
        assert tokens_count == candidate['novel_tokens'] == candidate['actual_novel_tokens']
        assert hasher.hexdigest() == candidate['stream_sha256'] and candidate['token_stream_valid']
        assert len(previous) < 120 or next_index == 0
        st = p.stat()
        assert (st.st_size, st.st_mtime_ns, st.st_ino) == (s['parquet_bytes'], s['parquet_mtime_ns'], s['parquet_inode'])
        for run_id, target in targets.items():
            if hasher.hexdigest() == target['stream_sha256']:
                start = int(candidate['global_start']); stop = start + row_count
                fk = families[start:stop]
                assert len(fk) == row_count and np.all(fk == fk[0])
                matched.append({'jina_run_id': run_id, 'minilm_shard': candidate['shard'],
                                'minilm_global_start': start, 'minilm_global_stop': stop,
                                'minilm_family_key_hex': bytes(fk[0]).hex(),
                                'novel_token_count': tokens_count,
                                'token_stream_sha256': hasher.hexdigest()})
    assert sorted(matched, key=lambda x:x['minilm_global_start']) == sorted(recovery['exact_token_stream_matches'], key=lambda x:x['minilm_global_start'])
    assert len(matched) == 3 and {x['jina_run_id'] for x in matched} == set(targets)

    input_sets = []
    for item in union['inputs'].values():
        read_bound(item)
        assert sha(item['keys']['path']) == item['keys']['sha256']
        arr = np.load(item['keys']['path'], allow_pickle=False)
        assert arr.dtype == np.dtype('V16') and len(arr) == item['keys']['rows']
        input_sets.append(set(map(bytes, arr)))
    expected = set.union(*input_sets)
    assert sha(union['output']['path']) == union['output']['sha256']
    final = np.load(union['output']['path'], allow_pickle=False)
    assert len(final) == len(expected) == 671042 and set(map(bytes, final)) == expected
    prior = set(map(bytes, np.load(union['inputs']['prior_shared_text_union_v3']['keys']['path'], allow_pickle=False)))
    assert len(expected-prior) == 13445
    result = {'schema':'manager-recovered-pile-bridge-review-v1', 'status':'passed',
              'recovery':bind(recovery_path), 'reuse':bind(reuse_path), 'union':bind(union_path),
              'reviewer':bind(__file__), 'replayed_candidate_streams':24, 'exact_recovered_matches':matched,
              'source_metadata_files_checked':177, 'source_metadata_rows':227613720,
              'reused_runs':18783, 'recovered_runs':2, 'old_match_keys':17601,
              'union_keys':671042, 'new_vs_prior':13445,
              'scope':'Independent 4093-row token-batch replay of all 24 candidate streams, live source metadata identities, all old key preservation, and exact union equality. Full metadata prefilter and prior stream reuse rely on reviewed retained implementations and bound receipts. Tokenizer vocabulary equivalence remains conditional.',
              'embeddings_opened':False, 'roles_allocated':False}
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('x') as f: json.dump(result, f, indent=2, sort_keys=True)
    print(json.dumps({'status':'passed','output':bind(output)}))


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--output', type=Path, required=True)
    review(p.parse_args().output)
