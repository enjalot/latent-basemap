"""Manager's independent replay of two repaired Pile document streams."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from .review_jina_pile_repair import ROOT, binding, sha


def main():
    descriptor = ROOT / 'datasets/jina-multilingual/identity/pile-target-descriptors-v3/target-descriptors.json'
    assert sha(descriptor) == 'bd9a36352c3131e07443555e4ac8cc5fab9c5c0ea65c0476a9602b3602dcc0b0'
    data = json.loads(descriptor.read_text())
    original = json.loads(Path(data['jina_family_receipt']['path']).read_text())
    assert sha(data['jina_family_receipt']['path']) == data['jina_family_receipt']['sha256']
    block = next(x for x in original['blocks'] if x['block'] == 'en-pile')
    offsets, cursor = {}, block['global_start']
    for item in block['parquet_sources']:
        offsets[Path(item['path']).name.split('-')[1]] = (cursor, item)
        cursor += item['rows_used']
    assert cursor == block['global_stop'] == 15_000_000
    family_binding = data['corrected_family_sidecar']
    assert sha(family_binding['path']) == family_binding['sha256'] == 'f33de05727f15622fdcb6ed2b28f4fff77df8531f0e757265448a8c1c8c575ce'
    families = np.load(family_binding['path'], mmap_mode='r')
    expected = {'00003': (64708, 67969, 1467430), '00007': (262106, 262147, 18249)}
    checked = []
    assert len(data['target_runs']) == 2
    for target in data['target_runs']:
        left, right, token_count = expected[target['shard']]
        base, source = offsets[target['shard']]
        assert (target['row_start'], target['row_stop']) == (left, right)
        assert (target['global_start'], target['global_stop']) == (base + left, base + right)
        path = Path(source['path']); stat = path.stat()
        assert (stat.st_size, stat.st_mtime_ns, stat.st_ino) == (source['bytes'], source['mtime_ns'], source['inode'])
        pf = pq.ParquetFile(path)
        assert hashlib.sha256(json.dumps(pf.metadata.to_dict(), sort_keys=True, separators=(',', ':'), default=str).encode()).hexdigest() == source['metadata_sha256']
        hasher = hashlib.sha256(); row = 0; seen = 0; novel = 0; previous = None
        for batch in pf.iter_batches(columns=['chunk_index', 'chunk_token_count', 'chunk_tokens'], batch_size=4096, use_threads=False):
            end = row + len(batch)
            if end > left:
                for position in range(max(0, left-row), min(len(batch), right-row)):
                    index, count, tokens = [batch.column(k)[position].as_py() for k in range(3)]
                    assert index == seen and count == len(tokens) and 0 < count <= 500
                    if previous is not None:
                        assert len(previous) == 500 and count >= 50 and previous[-50:] == tokens[:50]
                    values = tokens if previous is None else tokens[50:]
                    hasher.update(np.asarray(values, dtype='<i8').tobytes())
                    novel += len(values); seen += 1; previous = tokens
            row = end
            if row >= right:
                break
        assert seen == right-left and novel == token_count and len(previous) < 500
        assert hasher.hexdigest() == target['stream_sha256']
        keys = families[base+left:base+right]
        assert np.all(keys == keys[0]) and bytes(keys[0]).hex() == target['corrected_family_key_hex']
        after = path.stat()
        assert (stat.st_size, stat.st_mtime_ns, stat.st_ino) == (after.st_size, after.st_mtime_ns, after.st_ino)
        checked.append({'run_id': target['run_id'], 'shard': target['shard'], 'global_start': base+left,
                        'global_stop': base+right, 'chunks': seen, 'novel_tokens': novel,
                        'stream_sha256': hasher.hexdigest(), 'corrected_family_key_hex': bytes(keys[0]).hex()})
    out = ROOT / 'reports/jina-pile-target-descriptors-manager-audit-v1.json'
    assert not out.exists()
    out.write_text(json.dumps({'status': 'passed', 'failures': [], 'descriptor': binding(descriptor),
                              'independent_metadata_batch_rows': 4096, 'targets': checked,
                              'source_vectors_or_outcomes_opened': False, 'reviewer': binding(Path(__file__).resolve())}, indent=2) + '\n')
    print(json.dumps({'status': 'passed', 'report': binding(out)}))


if __name__ == '__main__':
    main()
