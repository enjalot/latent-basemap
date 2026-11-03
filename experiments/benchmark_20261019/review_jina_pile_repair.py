"""Independent full metadata replay of the Jina Pile family-key repair."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq


ROOT = Path('/data2/latent-basemap-research/benchmark-20261019')


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def binding(path):
    return {'path': str(path), 'sha256': sha(path)}


def main():
    identity = ROOT / 'datasets/jina-multilingual/identity'
    receipt_path = identity / 'family-batch-boundary-repair-v4.json'
    assert sha(receipt_path) == '5dcbbd2c0db55e45614208603de539af53b4af49adc1aaee96c2d3dd8ed49f07'
    receipt = json.loads(receipt_path.read_text())
    original_receipt_path = Path(receipt['source_family_receipt']['path'])
    assert sha(original_receipt_path) == '7c007fc16d930a75ec14ddd4fe3be5e6387ada26df1fc9e25fe45059c8f623ee'
    original = json.loads(original_receipt_path.read_text())
    original_code = ROOT / 'code/objects/6f6a4c63682fc5c2d28225f4b2d6e4135849b7e7841cef01598cef4a086945f8'
    assert sha(original_code) == original_code.name
    snapshot = ROOT / 'code/47151111efba18e14f21beaf876a2f54e88066346b4b14d5a3a6139a24fd462b.json'
    assert json.loads(snapshot.read_text())['files']['experiments/benchmark_20261019/extract_jina_multilingual_families.py'] == original_code.name
    job = json.loads((ROOT / 'jobs/jina-multilingual-family-identities-v3/receipt.json').read_text())
    assert job['source_snapshot_before']['path'] == str(snapshot)

    block = next(x for x in original['blocks'] if x['block'] == 'en-pile')
    start, stop = block['global_start'], block['global_stop']
    assert (start, stop, original['family_rows']) == (10_000_000, 15_000_000, 30_000_000)
    columns, omitted_global, file_evidence = [], [], []
    file_offset = 0
    for item in block['parquet_sources']:
        path = Path(item['path'])
        before = path.stat()
        assert (before.st_size, before.st_mtime_ns, before.st_ino) == (item['bytes'], item['mtime_ns'], item['inode'])
        pf = pq.ParquetFile(path)
        metadata_sha = hashlib.sha256(json.dumps(pf.metadata.to_dict(), sort_keys=True, separators=(',', ':'), default=str).encode()).hexdigest()
        assert metadata_sha == item['metadata_sha256']
        # Different read partition from both the original and repaired extractor.
        values = np.concatenate([np.asarray(b.column(0).to_numpy(zero_copy_only=False), dtype='<i8')
                                 for b in pf.iter_batches(columns=['chunk_index'], batch_size=50021, use_threads=False)])[:item['rows_used']]
        assert len(values) == item['rows_used']
        columns.append(values)
        # Reproduce only the original omission rule, independently of repaired labels.
        for left in range(0, len(values), 65536):
            batch = values[left:left + 65536]
            zero = np.flatnonzero(batch == 0)
            first = int(zero[0]) if len(zero) else len(batch)
            if first:
                omitted_global.extend(range(start + file_offset + left, start + file_offset + left + first))
        after = path.stat()
        assert (before.st_size, before.st_mtime_ns, before.st_ino) == (after.st_size, after.st_mtime_ns, after.st_ino)
        file_evidence.append({'path': str(path), 'rows_used': len(values), 'metadata_sha256': metadata_sha,
                              'chunk_index_bytes_sha256': hashlib.sha256(values.tobytes()).hexdigest()})
        file_offset += len(values)
    indices = np.concatenate(columns)
    assert len(indices) == 5_000_000 and indices[0] == 0 and np.all(indices >= 0)
    assert np.all((indices[1:] == 0) | (indices[1:] == indices[:-1] + 1))
    run_starts = np.flatnonzero(indices == 0)
    lengths = np.diff(np.r_[run_starts, len(indices)])
    keys = np.fromiter((np.void(hashlib.blake2b(f'en-pile:document-run:{i}'.encode(), digest_size=16).digest())
                        for i in range(1, len(run_starts) + 1)), dtype='V16', count=len(run_starts))
    expected = np.repeat(keys, lengths)
    old_path = Path(receipt['source_family_sidecar']['path'])
    new_path = Path(receipt['corrected_family_sidecar']['path'])
    assert sha(old_path) == 'a174a5ac6c1c15b34d8d72ca4636ea529230105841b3c3c5cd09865084a19d0c'
    assert sha(new_path) == 'f33de05727f15622fdcb6ed2b28f4fff77df8531f0e757265448a8c1c8c575ce'
    old, new = np.load(old_path, mmap_mode='r'), np.load(new_path, mmap_mode='r')
    assert old.dtype == new.dtype == np.dtype('V16') and old.shape == new.shape == (30_000_000,)
    assert np.array_equal(expected, new[start:stop])
    assert np.array_equal(old[:start], new[:start]) and np.array_equal(old[stop:], new[stop:])
    changed_rows = np.flatnonzero(old != new).astype('<i8')
    assert np.array_equal(changed_rows, np.asarray(omitted_global, dtype='<i8')) and len(changed_rows) == 3468
    assert len(run_starts) == receipt['block']['document_run_count_after'] == 1_312_503
    assert hashlib.sha256(indices.tobytes()).hexdigest() == receipt['source_metadata']['ordered_chunk_index_stream_sha256']
    result = {'schema': 'jina-pile-family-repair-independent-review-v1', 'status': 'passed', 'failures': [],
              'repair_receipt': binding(receipt_path), 'original_family_receipt': binding(original_receipt_path),
              'original_extractor_code': binding(original_code), 'original_source_snapshot': binding(snapshot),
              'original_sidecar': binding(old_path), 'corrected_sidecar': binding(new_path),
              'metadata_files': file_evidence, 'read_batch_rows': 50021, 'original_batch_rows': 65536,
              'recomputed_pile_rows': 5_000_000, 'recomputed_document_runs': len(run_starts),
              'changed_rows': len(changed_rows), 'changed_global_rows_sha256': hashlib.sha256(changed_rows.tobytes()).hexdigest(),
              'all_corrected_keys_equal_independent_full_stream_replay': True,
              'changed_mask_equals_original_omitted_batch_prefixes': True,
              'other_25000000_keys_bitwise_unchanged': True, 'all_chunk_indices_sequential_within_runs': True,
              'vectors_or_outcomes_opened': False, 'review_code': binding(Path(__file__).resolve()),
              'decision': 'Corrected family sidecar accepted for fresh historical protection and fresh same-seed role allocation; old roles and results remain invalidated.'}
    out = ROOT / 'reports/jina-pile-family-repair-manager-audit-v1.json'
    if out.exists():
        raise FileExistsError(out)
    out.write_text(json.dumps(result, indent=2, sort_keys=True) + '\n')
    print(json.dumps({'status': result['status'], 'report': binding(out), 'changed_rows': len(changed_rows)}))


if __name__ == '__main__':
    main()
