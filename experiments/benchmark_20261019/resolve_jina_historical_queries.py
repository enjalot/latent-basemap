"""Recover R0037 query identities from preserved sampling provenance only.

No old sealed query vectors or outcomes are opened. R0147's retained full
training-prefix equality proof and source inventory bind the historical row
namespace; the original per-corpus samples and permutation recover identities.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from .audit_roles import file_sha


ROOT = Path('/data2/latent-basemap-research/benchmark-20261019')
HISTORICAL = Path('/data/latent-basemap/runs/round-0147/queue')
KEYS = ['fineweb_idx', 'rpj_idx', 'pile_idx']
BLOCKS = ['en-fineweb-edu', 'en-redpajama', 'en-pile']


def translate(provenance, positions, current_offsets):
    """Map shuffled positions to unchanged per-corpus source row namespaces."""
    samples = [np.asarray(provenance[key]) for key in KEYS]
    perm = np.asarray(provenance['perm'])
    positions = np.asarray(positions)
    if perm.ndim != 1 or positions.ndim != 1 or perm.dtype.kind not in 'iu' or positions.dtype.kind not in 'iu':
        raise ValueError('historical positions and permutation must be integer vectors')
    if (len(perm) != sum(map(len, samples)) or np.any(positions < 0)
            or np.any(positions >= len(perm))):
        raise ValueError('historical position outside the preserved permutation')
    if not np.array_equal(np.sort(perm), np.arange(len(perm))):
        raise ValueError('historical permutation has repeated or missing positions')
    for sample in samples:
        if sample.ndim != 1 or sample.dtype.kind not in 'iu' or np.any(sample < 0) or np.any(sample[1:] <= sample[:-1]):
            raise ValueError('historical per-corpus samples must be strictly increasing')
    ends = np.cumsum([len(sample) for sample in samples])
    starts = np.r_[0, ends[:-1]]
    pre = perm[positions]
    corpus = np.searchsorted(ends, pre, side='right')
    rows = np.empty(len(positions), dtype=np.uint64)
    local = np.empty_like(rows)
    for index, sample in enumerate(samples):
        mask = corpus == index
        local[mask] = sample[pre[mask] - starts[index]]
        rows[mask] = local[mask] + int(current_offsets[index])
    return rows, corpus, local


def resolve(output_dir):
    started = time.monotonic()
    output = Path(output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    if (output / 'r0037-protected-source-rows.u64.npy').exists():
        raise FileExistsError('historical query identity output already exists')
    bindings = []
    def bind(path, expected=None):
        path = Path(path).resolve()
        digest = file_sha(path)
        if expected and digest != expected:
            raise ValueError(f'historical evidence binding changed: {path}')
        record = {'path': str(path), 'sha256': digest}
        bindings.append(record)
        return json.loads(path.read_text()) if path.suffix == '.json' else record
    queue = bind(HISTORICAL / 'queue.json', '81b73a7003fb7a4c83cd17b0199df155e9b20190583f2913e3325f40743ea4a3')
    old_receipt_path = HISTORICAL / 'artifacts/historical-eligibility-selection/selection-receipt.json'
    historical = bind(old_receipt_path)
    proof = historical['raw_historical_mapping_proof']
    if (proof.get('exact_array_equal') is not True or proof.get('validated_rows') != 2_000_000
            or proof.get('payload_sha256') != '0417424652affc27f2b7d0115db2d62b41497f34c356bede8787712b74efb2cf'):
        raise ValueError('historical full training-prefix equality proof does not match')
    job = queue['jobs'][0]
    provenance_path = Path(job['historical_provenance']['canonical_path'])
    bind(provenance_path, '5b398f0f12c00ff13ed219392031c3116aa939acdf05319cdd723d2b26ad8076')
    inventory = bind(job['inventory']['canonical_path'], job['inventory']['sha256'])
    with np.load(provenance_path, allow_pickle=False) as archive:
        if set(archive.files) != {'seed', 'perm', *KEYS} or int(archive['seed']) != 42:
            raise ValueError('historical sampling contract changed')
        provenance = {key: archive[key] for key in ['perm', *KEYS]}
    query_path = Path('/data/latent-basemap/runs/round-0037/queue/inputs/oos-query-row-ids.npy')
    bind(query_path)
    query_positions = np.load(query_path, allow_pickle=False)
    expected = np.sort(np.random.RandomState(20260727).choice(
        np.arange(2_000_000, 4_000_000, dtype=np.int64), 20_000, replace=False))
    if not np.array_equal(query_positions, expected):
        raise ValueError('retained historical queries do not replay the frozen R0027/R0037 selector')
    current = bind(ROOT / 'datasets/jina-multilingual/identity/family-identity-receipt-v3.json')
    if current['status'] != 'verified' or current['family_rows'] != 30_000_000:
        raise ValueError('current multilingual source identity is not verified')
    current_blocks = {block['block']: block for block in current['blocks']}
    offsets, joins = [], []
    for key, block_name in zip(KEYS, BLOCKS):
        block = current_blocks[block_name]
        old_dataset = block['chunks_dir'] + '-jina-v5-nano'
        old = inventory['inventory'][old_dataset]
        # Historical manifests explicitly associate each output with its
        # original parquet name and row count. Current metadata is the exact
        # sorted prefix of that same source chunk directory.
        old_manifest_path = Path(old['root']) / 'manifest.json'
        expected_old_manifest = next(entry for entry in old['auxiliary_manifests']
                                     if Path(entry['canonical_path']) == old_manifest_path)
        old_manifest = bind(old_manifest_path, expected_old_manifest['sha256'])
        old_shards = old['shards']
        parquet_prefix = block['parquet_sources'][:len(old_shards)]
        if len(parquet_prefix) != len(old_shards) or len(old_manifest['shards']) != len(old_shards):
            raise ValueError('historical source does not match a full current parquet prefix')
        total = 0
        for old_shard, producer, parquet in zip(old_shards, old_manifest['shards'], parquet_prefix):
            raw_path = Path(old_shard['canonical_path'])
            parquet_path = Path(parquet['path'])
            if (raw_path.stem != parquet_path.stem or producer['shard'] != parquet_path.name
                    or producer.get('out_path', str(raw_path)) != str(raw_path)
                    or producer['n'] != old_shard['rows'] or parquet['rows'] != old_shard['rows']
                    or parquet['rows_used'] != parquet['rows']):
                raise ValueError(f'historical/current source shard join failed: {raw_path}')
            stat = parquet_path.stat()
            if (stat.st_size, stat.st_mtime_ns, stat.st_ino) != (parquet['bytes'], parquet['mtime_ns'], parquet['inode']):
                raise ValueError(f'current source metadata changed: {parquet_path}')
            total += old_shard['rows']
        if total != old['rows'] or int(provenance[key].max()) >= total:
            raise ValueError('historical per-corpus source range is inconsistent')
        if total > block['global_stop'] - block['global_start']:
            raise ValueError('historical rows extend outside current English prefix')
        offsets.append(block['global_start'])
        joins.append({'corpus': old_dataset, 'current_block': block_name,
                      'historical_rows': total, 'historical_shards': len(old_shards),
                      'current_global_start': block['global_start'],
                      'join': 'same sorted parquet stems, complete per-shard row counts, bound original producer manifests and current metadata stat identities'})
    rows, corpus, source_rows = translate(provenance, query_positions, offsets)
    if len(np.unique(rows)) != 20_000:
        raise ValueError('historical query mapping lost unique identities')
    protected_path = output / 'r0037-protected-source-rows.u64.npy'
    np.save(protected_path, np.sort(rows), allow_pickle=False)
    for path in ['/data/latent-basemap/build_8m_sample.py', '/data/latent-basemap/build_nested_fuzzy.py',
                 '/data/latent-basemap/logs/build_8m.log', '/data/latent-basemap/logs/build_nested_fuzzy.log',
                 '/home/enjalot/code/latent-sae/experiments/embed_jina_local.py',
                 '/home/enjalot/code/latent-data-modal/embed_jina30m_cpu.py',
                 '/home/enjalot/code/latent-basemap/basemap/round0027_program.py']:
        bind(path)
    result = {
        'schema': 'benchmark-r0037-protected-query-identity-recovery-v1', 'status': 'verified',
        'protected_rows': {'path': str(protected_path), 'sha256': file_sha(protected_path),
                           'shape': [20_000], 'dtype': 'uint64'},
        'query_count': 20_000, 'historical_shuffle_rows': len(provenance['perm']),
        'historical_query_selector_replayed': True,
        'queries_by_corpus': {BLOCKS[index]: int(np.count_nonzero(corpus == index)) for index in range(3)},
        'historical_source_to_current_prefix_joins': joins,
        'mapping': 'preserved perm[query_position] -> corpus sample index -> original per-corpus chunk row -> current prompted English block offset',
        'prior_mapping_proof': proof, 'evidence': bindings,
        'exclusion_requirement': 'Seed full-source closure with these rows across document families, exact chunk text and current stored-vector digests; different raw/prompted vectors are linked by source identity, not numeric equality.',
        'limits': 'Uses the retained independently reviewed R0147 full training-prefix proof and producer row-order lineage. It does not reopen old sealed query embeddings to repeat a value comparison.',
        'checks': {'old_sealed_query_vectors_opened': False, 'embedding_payloads_opened': False,
                   'test_outcomes_read': False, 'old_selector_ids_only': True},
        'seconds': time.monotonic() - started,
    }
    receipt = output / 'r0037-protected-source-rows-receipt.json'
    receipt.write_text(json.dumps(result, indent=2, sort_keys=True) + '\n')
    print(json.dumps({key: result[key] for key in ['status', 'query_count', 'queries_by_corpus', 'seconds']}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', required=True)
    resolve(parser.parse_args().output_dir)
