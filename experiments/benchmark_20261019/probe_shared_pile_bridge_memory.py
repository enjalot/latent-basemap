"""Bounded-memory probe for one selected Jina Pile shard; metadata only."""
from __future__ import annotations

import hashlib
import json
import resource
from pathlib import Path

import numpy as np

from .verify_r0171_pile_documents import (
    check_source_stat,
    compact_query_run,
    select_target_runs,
    sha,
    stream_docs,
)

ROOT = Path('/data2/latent-basemap-research/benchmark-20261019')
IDENTITY = ROOT / 'datasets/jina-multilingual/identity'
OUT = ROOT / 'reports/shared-prior-pile-token-bridge-memory-probe-v1.json'


def main() -> None:
    jrec_path = IDENTITY / 'family-identity-receipt-v3.json'
    jrec = json.loads(jrec_path.read_text())
    block = next(x for x in jrec['blocks'] if x['block'] == 'en-pile')
    selected_paths = [
        IDENTITY / 'r0037-protected-source-rows.u64.npy',
        IDENTITY / 'protected-eval-common-rows.i64.npy',
        IDENTITY / 'shared-protection-bridge-v1/r0171-protected-source-rows.u64.npy',
    ]
    selected = np.concatenate([
        np.asarray(np.load(path, mmap_mode='r'), dtype=np.int64)
        for path in selected_paths])
    selected = np.unique(selected[(selected >= int(block['global_start'])) &
                                   (selected < int(block['global_stop']))])
    families = np.load(IDENTITY / 'family-keys.v16.v3.npy', mmap_mode='r')
    target_keys = {bytes(families[row]) for row in selected}
    target_keys.discard(bytes(16))
    offset = int(block['global_start'])
    sources = block['parquet_sources']
    target_source = None
    local_targets = None
    for source in sources:
        stop = offset + int(source['rows_used'])
        hits = selected[(selected >= offset) & (selected < stop)] - offset
        if len(hits):
            target_source, local_targets = source, hits
            break
        offset = stop
    if target_source is None:
        raise RuntimeError('no selected source rows found in Pile block')
    path = Path(target_source['path'])
    before = check_source_stat(path, target_source, prefix='')
    runs = stream_docs(path, offset, families, int(target_source['rows_used']), 50, 500)
    picked, coverage = select_target_runs(runs, local_targets, target_keys)
    after = check_source_stat(path, target_source, prefix='')
    if before != after:
        raise RuntimeError('source parquet identity changed during probe')
    compact = [compact_query_run(
        run, run_id=f"probe-{run['document_ordinal']}-{run['row_start']}",
        shard=Path(target_source['path']).name.split('-')[1]) for run in picked]
    receipt = {
        'schema': 'shared-prior-pile-token-bridge-bounded-memory-probe-v1',
        'status': 'complete',
        'source_receipt': {'path': str(jrec_path), 'sha256': sha(jrec_path)},
        'source': {'path': str(path.resolve()), 'rows_read': int(target_source['rows_used']),
                   'metadata_sha256': target_source.get('metadata_sha256'),
                   'stat_before': before, 'stat_after': after},
        'selectors': [{'path': str(path.resolve()), 'sha256': sha(path)}
                      for path in selected_paths],
        'coverage': coverage,
        'retained_query_runs': len(compact),
        'retained_token_array_count': sum('tokens' in run for run in compact),
        'query_run_metadata_sha256': hashlib.sha256(json.dumps(
            [{'run_id': run['run_id'], 'token_stream_sha256': run['token_stream_sha256'],
              'family_key': bytes(run['family_key']).hex(), 'token_count': run['token_count']}
             for run in compact], sort_keys=True, separators=(',', ':')).encode()).hexdigest(),
        'peak_rss_bytes': int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024,
        'checks': {'embeddings_opened': False, 'outcomes_read': False,
                   'query_token_runs_retained': False, 'chunk_metadata_opened': True},
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps({'receipt': str(OUT), 'peak_rss_bytes': receipt['peak_rss_bytes'],
                      'runs': len(compact), 'selected_rows': coverage['target_row_count']},
                     indent=2))


if __name__ == '__main__':
    main()
