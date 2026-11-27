"""Measure prospective title-only page costs on a fixed uniform training sample."""
import gzip
import hashlib
import json
import os
import struct
import time
from collections import Counter, defaultdict

import numpy as np
import pyarrow as pa
import pyarrow.dataset as ds
from threadpoolctl import threadpool_limits

from hierarchy_common import H, ROOT, checked, guard, now, read, sha, write

OUT = H / 'openalex-title-pack-cost-v2'
WAIT = H / 'openalex-secondary-seed-audit-v1'
PAGE_ROWS = 8


def check():
    guard(float(os.environ['HIERARCHY_STUDY_DEADLINE']))


def utf16_units(value):
    return len(value.encode('utf-16-le')) // 2


def compact_record(row, work_id):
    original = row['title'] or ''
    assert isinstance(original, str)
    # Matches the browser's UTF-16 text length limit without splitting a surrogate pair.
    text = original.encode('utf-16-le')[:24000].decode('utf-16-le', errors='ignore')
    identity = f'W{int(work_id)}'
    assert identity[1:].isdigit() and int(work_id) > 0
    record = [text, identity, 0, f'https://openalex.org/{identity}',
              'openalex', int(row['row']), str(row['year']) if row['year'] else '', True]
    assert len(record) == 8 and utf16_units(text) <= 12000
    assert 0 <= record[5] < 203725202
    return record, text != original


def pack(name, records, order):
    directory = OUT / name
    directory.mkdir()
    started = time.monotonic()
    sizes, raw_sizes = [], []
    with (directory / 'pages.bin').open('xb') as data, (directory / 'pages.idx').open('xb') as index:
        for begin in range(0, len(order), PAGE_ROWS):
            if begin % 8192 == 0:
                check()
            page = [records[int(i)] for i in order[begin:begin + PAGE_ROWS]]
            raw = json.dumps(page, ensure_ascii=False, separators=(',', ':')).encode('utf-8')
            assert len(raw) <= 512 * 1024
            encoded = gzip.compress(raw, compresslevel=1, mtime=0)
            index.write(struct.pack('<QI', data.tell(), len(encoded)))
            data.write(encoded)
            sizes.append(len(encoded))
            raw_sizes.append(len(raw))
    compression_seconds = time.monotonic() - started
    # The existing offline writer keeps a separate 16-byte text digest per row.
    with (directory / 'hashes.bin').open('xb') as hashes:
        for i in order:
            hashes.write(hashlib.sha256(records[int(i)][0].encode('utf-8')).digest()[:16])
    verify_start = time.monotonic()
    offset = 0
    with (directory / 'pages.bin').open('rb') as data, (directory / 'pages.idx').open('rb') as index:
        for begin in range(0, len(order), PAGE_ROWS):
            if begin % 8192 == 0:
                check()
            stored_offset, length = struct.unpack('<QI', index.read(12))
            assert stored_offset == offset
            data.seek(stored_offset)
            decoded = json.loads(gzip.decompress(data.read(length)))
            assert decoded == [records[int(i)] for i in order[begin:begin + PAGE_ROWS]]
            offset += length
        assert not index.read(1) and not data.read(1)
    assert offset == (directory / 'pages.bin').stat().st_size
    sizes = np.asarray(sizes, np.uint32)
    np.save(directory / 'page-bytes.u32.npy', sizes)
    np.save(directory / 'order.u32.npy', order.astype(np.uint32))
    result = {
        'rows': len(order), 'pages': len(sizes),
        'gzip_level': 1, 'gzip_mtime': 0, 'page_rows': PAGE_ROWS,
        'page_bytes_quantiles_0_50_95_99_100': np.quantile(sizes, [0, .5, .95, .99, 1]).tolist(),
        'page_bytes_mean': float(sizes.mean()),
        'decoded_page_bytes_max': int(max(raw_sizes)),
        'compression_seconds': compression_seconds,
        'all_page_roundtrip_seconds': time.monotonic() - verify_start,
        'all_page_offsets_and_identity_roundtrips_exact': True,
        'files': {p.name: {'bytes': p.stat().st_size, 'sha256': sha(p)}
                  for p in directory.iterdir() if p.is_file()},
    }
    count = 125130657
    result['full_cohort_extrapolation_bytes'] = {
        'pages_point_estimate': float(sizes.mean()) * ((count + PAGE_ROWS - 1) // PAGE_ROWS),
        'page_index_exact': ((count + PAGE_ROWS - 1) // PAGE_ROWS) * 12,
        'optional_offline_text_hashes_exact': count * 16,
    }
    write(directory / 'complete.json', result)
    return result


def run():
    launch_start = time.monotonic()
    plan = read(H / 'openalex-title-pack-cost-intent-v2.json')
    write(OUT / 'contract.json', plan)
    while not (WAIT / 'terminal.json').exists():
        check()
        time.sleep(5)
    # Only a CPU scheduling dependency: a negative/failed seed check does not change this sample.
    active_start = time.monotonic()
    bindings = dict(plan['input_sha256'])
    for path, digest in bindings.items():
        check()
        checked(path, digest)
    uniform_path = ROOT / 'training/uniform-12000000/graph/store_rows.u32.npy'
    pool_path = ROOT / 'qualified-selection/pool_store_rows.u32.npy'
    pool_receipt = read(ROOT / 'qualified-selection/complete.json')
    checked(pool_path, pool_receipt['files'][pool_path.name]['sha256'])
    bindings[str(pool_path)] = sha(pool_path)
    pool = np.load(pool_path, mmap_mode='r')
    uniform = np.load(uniform_path, mmap_mode='r')
    assert len(uniform) == 12000000
    np.testing.assert_array_equal(uniform, pool[:len(uniform)])
    chosen = np.sort(np.random.default_rng(plan['selection_seed']).choice(uniform, plan['sample_rows'], replace=False)).astype(np.uint32)
    assert len(np.unique(chosen)) == len(chosen) and chosen.min() >= 260000
    source_path = ROOT / 'candidate-pool/source_rows.u32.npy'
    source = np.load(source_path, mmap_mode='r')
    candidate_receipt = read(ROOT / 'candidate-pool/selection.json')
    checked(source_path, candidate_receipt['files'][source_path.name]['sha256'])
    bindings[str(source_path)] = sha(source_path)
    sources = source[chosen]
    for path in sorted((ROOT / 'candidate-pool/shards').glob('*.json')):
        check()
        receipt = read(path)
        metadata = ROOT / 'candidate-pool' / receipt['metadata_file']
        checked(metadata, receipt['metadata_sha256'])
        bindings[str(path)] = sha(path)
        bindings[str(metadata)] = receipt['metadata_sha256']
    pa.set_cpu_count(2)
    pa.set_io_thread_count(1)
    metadata_start = time.monotonic()
    table = ds.dataset(ROOT / 'candidate-pool/metadata', format='parquet').to_table(
        columns=['store_row', 'row', 'title', 'field', 'year', 'type'],
        filter=ds.field('store_row').isin(chosen.tolist()), use_threads=False)
    rows = sorted(table.to_pylist(), key=lambda row: row['store_row'])
    np.testing.assert_array_equal([row['store_row'] for row in rows], chosen)
    np.testing.assert_array_equal([row['row'] for row in rows], sources)
    metadata_seconds = time.monotonic() - metadata_start
    cohort = ROOT / 'projection-cohort'
    receipt = read(cohort / 'complete.json')
    for name in ['source_rows.u32.npy', 'work_ids.u64.npy', 'flags.u8.npy']:
        check()
        checked(cohort / name, receipt['files'][name]['sha256'])
        bindings[str(cohort / name)] = receipt['files'][name]['sha256']
    full_sources = np.load(cohort / 'source_rows.u32.npy', mmap_mode='r')
    full_ids = np.load(cohort / 'work_ids.u64.npy', mmap_mode='r')
    map_rows = np.searchsorted(full_sources, sources)
    assert map_rows.max() < len(full_sources)
    np.testing.assert_array_equal(full_sources[map_rows], sources)
    ids = full_ids[map_rows]
    assert len(np.unique(ids)) == len(ids)
    for name, values in [('sample_store_rows.u32.npy', chosen), ('sample_source_rows.u32.npy', sources),
                         ('sample_map_rows.u32.npy', map_rows.astype(np.uint32)), ('work_ids.u64.npy', ids)]:
        np.save(OUT / name, values)
    records, truncated = [], 0
    cohort_counts = {key: Counter() for key in ['field', 'decade', 'type']}
    cohort_title_bytes = {key: defaultdict(list) for key in cohort_counts}
    for row, identity in zip(rows, ids):
        record, was_truncated = compact_record(row, identity)
        records.append(record)
        truncated += was_truncated
        labels = {'field': row['field'] or 'unknown', 'type': row['type'] or 'unknown',
                  'decade': f"{row['year'] // 10 * 10}s" if row['year'] and row['year'] > 0 else 'unknown'}
        for key, label in labels.items():
            cohort_counts[key][str(label)] += 1
            cohort_title_bytes[key][str(label)].append(len(record[0].encode('utf-8')))
    results = {}
    orders = {'source_order': np.argsort(sources, kind='stable'),
              'random_order': np.random.default_rng(plan['permutation_seed']).permutation(len(chosen))}
    for name, order in orders.items():
        results[name] = pack(name, records, order)
    write(OUT / 'input-bindings.json', bindings)
    write(OUT / 'cohorts.json', {key: {label: {'rows': count, 'mean_title_utf8_bytes':
          float(np.mean(cohort_title_bytes[key][label]))} for label, count in counts.items()}
          for key, counts in cohort_counts.items()})
    write(OUT / 'summary.json', {
        'status': 'complete', 'utc': now(), 'seconds_including_queue': time.monotonic() - launch_start,
        'active_seconds': time.monotonic() - active_start, 'metadata_read_seconds': metadata_seconds,
        'sample_rows': len(chosen), 'source_population': 'fixed qualified uniform12M training support',
        'selection_seed': plan['selection_seed'], 'permutation_seed': plan['permutation_seed'],
        'titles_truncated_at12000_UTF16_units': truncated, 'empty_titles': sum(not r[0] for r in records),
        'title_utf8_bytes_quantiles_0_50_95_99_100': np.quantile([len(r[0].encode('utf-8')) for r in records], [0, .5, .95, .99, 1]).tolist(),
        'input_bindings_sha256': sha(OUT / 'input-bindings.json'),
        'root_files': {p.name: {'bytes': p.stat().st_size, 'sha256': sha(p)}
                       for p in sorted(OUT.glob('*.npy'))},
        'cohorts_sha256': sha(OUT / 'cohorts.json'), 'orders': results,
        'identity_exact': True, 'embedding_or_abstracts_read': False, 'GPU_used': False,
        'confirmation_or_final_test_used': False, 'production_package_created': False,
        'scope': 'Prospective title-only compact record8, current textpack gzip1/page8/index12 format. Uniform training sample; selected source-order pages are not contiguous full-corpus pages. Two orders are compression sensitivity checks, not uncertainty bounds or confidence intervals. Extrapolations exclude geometry, ID lookup, coordinates, labels, filesystem/object framing and transfer/retry costs. Optional16-byte title hashes are offline provenance, not browser payload. All-page identity/decompression roundtrips are checked; browser/package integration remains separate.',
    })


if __name__ == '__main__':
    with threadpool_limits(limits=2):
        run()
