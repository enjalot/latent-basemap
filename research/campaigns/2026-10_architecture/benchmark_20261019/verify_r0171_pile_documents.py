"""Compare R0171 Pile document token streams across 500/120-token chunkers.

This metadata-only check reads chunk_index/chunk_tokens from the two Pile
source shards containing the heldout rows. It never reads embeddings or scores.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import gc
import multiprocessing
import os
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pyarrow.parquet as pq


ROOT = Path('/data2/latent-basemap-research/benchmark-20261019')
JINA_ROOT = ROOT / 'datasets/jina-multilingual/identity'
MINILM_ROOT = ROOT / 'datasets/minilm-mix/identity'
OUT_ROOT = JINA_ROOT / 'shared-prior-pile-document-bridge-v6'


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def claim_output_directory(path: Path) -> None:
    """Create a fresh output root before reading bulk metadata; never overwrite."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.mkdir(exist_ok=False)


def check_source_stat(path: Path, source: dict, *, prefix: str) -> dict:
    """Check a parquet's live identity against the bound source receipt."""
    st = path.stat()
    actual = {'bytes': int(st.st_size), 'mtime_ns': int(st.st_mtime_ns),
              'inode': int(st.st_ino)}
    expected = {'bytes': int(source[f'{prefix}bytes']),
                'mtime_ns': int(source[f'{prefix}mtime_ns']),
                'inode': int(source[f'{prefix}inode'])}
    if actual != expected:
        raise RuntimeError(f'parquet identity changed at {path}: expected={expected} actual={actual}')
    return actual


def final_summary(outputs: list[dict], query_runs: list[dict], coverage: dict,
                  scanned_files: list[dict], expected_files: int) -> dict:
    """Assemble auditable run/family counts and scan status for the final receipt."""
    scan_complete = (bool(outputs) and len(scanned_files) == expected_files and
                     not coverage['missing_rows'] and not coverage['missing_family_keys'] and
                     coverage['covered_row_count'] == coverage['target_row_count'] and
                     coverage['covered_family_key_count'] == coverage['target_family_key_count'] and
                     all(x['jina_reconstruction_valid'] and x['complete_document_boundary']
                         for x in outputs))
    unmatched = [x['run_id'] for x in outputs if not x['minilm_exact_document_matches']]
    unverified = [x['run_id'] for x in outputs
                  if not x['jina_reconstruction_valid'] or not x['complete_document_boundary']]
    matched_count = len(outputs) - len(unmatched)
    if not scan_complete:
        status = 'incomplete'
    elif unmatched and matched_count:
        status = 'complete_with_matches_and_unmatched'
    elif unmatched:
        status = 'complete_with_unmatched'
    else:
        status = 'complete_all_matched'
    return {
        'scan_complete': bool(scan_complete),
        'status': status,
        'query_run_count': len(query_runs),
        'query_family_count': len({bytes(run['family_key']) for run in query_runs}),
        'fully_reconstructed_count': sum(x['jina_reconstruction_valid'] and
                                         x['complete_document_boundary'] for x in outputs),
        'unmatched_or_unverified_run_ids': sorted(set(unmatched + unverified)),
    }


def compact_query_run(run: dict, *, run_id: str, shard: str) -> dict:
    """Retain only stable run metadata and its incremental token-stream hash."""
    result = dict(run)
    result.update({'run_id': run_id, 'shard': shard})
    return result


def token_digest(tokens: list[int]) -> str:
    return hashlib.sha256(np.asarray(tokens, dtype='<i8').tobytes()).hexdigest()


def document_runs(rows, *, overlap: int, chunk_size: int):
    """Rebuild every document run; only reset or a short terminal chunk proves its end."""
    current = None
    ordinal = -1

    def finish(boundary_complete: bool):
        if current is None:
            return None
        return {
            'document_ordinal': ordinal,
            'family_key': current['family_key'],
            'row_start': current['row_start'],
            'row_stop': current['row_stop'],
            'token_count': current['token_count'],
            'token_stream_sha256': current['token_hasher'].hexdigest(),
            'valid': current['valid'],
            'boundary_complete': bool(boundary_complete),
        }

    for local_row, index, raw_tokens, token_count, family_key in rows:
        index = int(index)
        tokens = [int(x) for x in raw_tokens]
        count = int(token_count)
        if index == 0:
            completed = finish(boundary_complete=True)
            if completed is not None:
                yield completed
            ordinal += 1
            current = {
                'family_key': family_key,
                'row_start': int(local_row),
                'row_stop': int(local_row),
                'token_count': 0,
                'token_hasher': hashlib.sha256(),
                'valid': True,
                'previous_index': -1,
                'last_tokens': [],
                'last_count': None,
            }
        elif current is None:
            continue

        if current is None:
            continue
        if count != len(tokens) or count <= 0 or count > chunk_size:
            current['valid'] = False
        if index != current['previous_index'] + 1:
            current['valid'] = False
        if index > 0 and current['last_count'] is not None and current['last_count'] < chunk_size:
            current['valid'] = False
        if family_key != current['family_key']:
            current['valid'] = False
        if index == 0:
            novel_tokens = tokens
        else:
            last = current['last_tokens']
            if (len(last) < overlap or len(tokens) < overlap or
                    last[-overlap:] != tokens[:overlap]):
                current['valid'] = False
            novel_tokens = tokens[overlap:]
        current['token_hasher'].update(np.asarray(novel_tokens, dtype='<i8').tobytes())
        current['token_count'] += len(novel_tokens)
        current['previous_index'] = index
        current['last_tokens'] = tokens
        current['last_count'] = count
        current['row_stop'] = int(local_row) + 1

    if current is not None:
        # A short final chunk is terminal by the registered chunker contract.
        # A full-size final chunk at EOF could be a truncated document prefix.
        terminal = current['last_count'] is not None and current['last_count'] < chunk_size
        completed = finish(boundary_complete=terminal)
        if completed is not None:
            yield completed


def select_target_runs(runs, target_rows, target_family_keys):
    """Keep every run touched by a selected row and report both coverage gaps."""
    targets = np.asarray(sorted(set(int(x) for x in target_rows)), dtype=np.int64)
    target_keys = {bytes(x) for x in target_family_keys}
    cursor = 0
    selected = []
    covered_rows = []
    found_keys = set()
    for run in runs:
        start, stop = int(run['row_start']), int(run['row_stop'])
        while cursor < len(targets) and targets[cursor] < start:
            cursor += 1
        hits = []
        while cursor < len(targets) and targets[cursor] < stop:
            hits.append(int(targets[cursor]))
            cursor += 1
        key = bytes(run['family_key'])
        if hits or key in target_keys:
            record = dict(run)
            record['selected_rows'] = hits
            selected.append(record)
            covered_rows.extend(hits)
            found_keys.add(key)
    return selected, {
        'target_row_count': len(targets),
        'covered_row_count': len(covered_rows),
        'missing_rows': sorted(set(map(int, targets)) - set(covered_rows)),
        'target_family_key_count': len(target_keys),
        'covered_family_key_count': len(target_keys & found_keys),
        'missing_family_keys': sorted(k.hex() for k in target_keys - found_keys),
    }


def stream_docs(path: Path, offset: int, family_keys: np.ndarray,
                row_limit: int | None, overlap: int, chunk_size: int):
    """Yield all reconstructed runs in exactly the source-receipt row prefix."""
    pf = pq.ParquetFile(path)
    def iter_rows():
        local_row = 0
        for batch in pf.iter_batches(columns=['chunk_index', 'chunk_tokens', 'chunk_token_count'],
                                     batch_size=2048, use_threads=False):
            indices = batch.column(0).to_pylist()
            chunks = batch.column(1).to_pylist()
            counts = batch.column(2).to_pylist()
            take = len(indices) if row_limit is None else min(len(indices), row_limit - local_row)
            for i in range(take):
                key = bytes(family_keys[offset + local_row + i])
                yield local_row + i, indices[i], chunks[i], counts[i], key
            local_row += take
            if row_limit is not None and local_row >= row_limit:
                break
        if row_limit is not None and local_row != row_limit:
            raise ValueError(f'source metadata row prefix is short: {local_row}/{row_limit} at {path}')
    yield from document_runs(iter_rows(), overlap=overlap, chunk_size=chunk_size)


def scan_minilm_shard_group(sources, family_path: str, query_digests_by_hash: dict,
                            checkpoint_dir: str):
    """Scan an assigned independent shard list and write per-shard evidence."""
    os.environ.update({'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1',
                       'MKL_NUM_THREADS': '1', 'NUMEXPR_NUM_THREADS': '1',
                       'ARROW_NUM_THREADS': '1'})
    family = np.load(family_path, mmap_mode='r')
    checkpoints = Path(checkpoint_dir)
    results = []
    for source in sources:
        path = Path(source['parquet_path'])
        before = check_source_stat(path, source, prefix='parquet_')
        shard_no = path.name.split('-')[1]
        scanned_rows = int(source['parquet_rows'])
        shard_matches: dict[str, list[dict]] = {}
        for run in stream_docs(path, int(source['global_start']), family,
                               scanned_rows, 12, 120):
            if not run['valid'] or not run['boundary_complete']:
                continue
            digest = run['token_stream_sha256']
            for query_id in query_digests_by_hash.get(digest, []):
                shard_matches.setdefault(query_id, []).append({
                    'shard': shard_no,
                    'document_ordinal': int(run['document_ordinal']),
                    'row_start': int(run['row_start']),
                    'boundary_complete': True,
                    'family_key_hex': bytes(run['family_key']).hex(),
                    'token_count': int(run['token_count']),
                })
        after = check_source_stat(path, source, prefix='parquet_')
        if after != before:
            raise RuntimeError(f'parquet changed during scan: {path}')
        result = {'path': str(path.resolve()), 'shard': shard_no,
                  'rows_read': scanned_rows,
                  'stat_before': before, 'stat_after': after,
                  'metadata_sha256': source.get('parquet_metadata_sha256'),
                  'matches': shard_matches}
        checkpoint = checkpoints / f"minilm-pile-{shard_no}.json"
        temporary = checkpoint.with_suffix('.json.tmp')
        temporary.write_text(json.dumps(result, separators=(',', ':')) + '\n')
        os.replace(temporary, checkpoint)
        results.append(result)
    return results


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--output-dir', default=str(OUT_ROOT))
    args = ap.parse_args()
    out = Path(args.output_dir)
    claim_output_directory(out)
    (out / 'minilm-shard-checkpoints').mkdir()
    (out / 'jina-shard-checkpoints').mkdir()

    jrec_path = JINA_ROOT / 'family-identity-receipt-v3.json'
    mrec_path = MINILM_ROOT / 'family-identity-receipt.json'
    jrec = json.loads(jrec_path.read_text())
    mrec = json.loads(mrec_path.read_text())
    jblock = next(x for x in jrec['blocks'] if x['block'] == 'en-pile')
    joffset = int(jblock['global_start'])
    m_sources = [x for x in mrec['sources'] if x['corpus'] == 'pile']
    j_sources = jblock['parquet_sources']
    jpath_rows = {Path(x['path']).name[-18:-13]: x for x in j_sources}
    mpath_rows = {Path(x['parquet_path']).name[-18:-13]: x for x in m_sources}
    r0037_path = JINA_ROOT / 'r0037-protected-source-rows.u64.npy'
    eval_common_path = JINA_ROOT / 'protected-eval-common-rows.i64.npy'
    r0171_path = JINA_ROOT / 'shared-protection-bridge-v1/r0171-protected-source-rows.u64.npy'
    selected_global = np.concatenate((
        np.asarray(np.load(r0037_path, mmap_mode='r'), dtype=np.int64),
        np.asarray(np.load(eval_common_path, mmap_mode='r'), dtype=np.int64),
        np.asarray(np.load(r0171_path, mmap_mode='r'), dtype=np.int64)))
    jfamily = np.load(JINA_ROOT / 'family-keys.v16.v3.npy', mmap_mode='r')
    selected_pile = np.unique(selected_global[(selected_global >= joffset) &
                                              (selected_global < int(jblock['global_stop']))])
    selected_doc_keys: set[bytes] = {bytes(jfamily[row]) for row in selected_pile}
    selected_doc_keys.discard(bytes(16))

    # Rebuild every run in the selected source prefixes. Select by both source
    # row and family key so repeated conservative family keys cannot overwrite
    # one another and no selected selector is silently dropped.
    query_runs: list[dict] = []
    query_coverage = {'target_row_count': int(len(selected_pile)), 'covered_row_count': 0,
                      'missing_rows': [], 'target_family_key_count': 0,
                      'covered_family_key_count': 0, 'missing_family_keys': []}
    found_query_family_keys: set[bytes] = set()
    jina_scanned = []
    query_coverage['target_family_key_count'] = len(selected_doc_keys)
    current_offset = joffset
    for shard in j_sources:
        name = Path(shard['path']).name
        shard_no = name.split('-')[1]
        rows_used = int(shard['rows_used'])
        local_targets = selected_pile[(selected_pile >= current_offset) &
                                      (selected_pile < current_offset + rows_used)] - current_offset
        source_path = Path(shard['path'])
        before = check_source_stat(source_path, shard, prefix='')
        runs = stream_docs(source_path, current_offset, jfamily, rows_used, 50, 500)
        picked, coverage = select_target_runs(runs, local_targets, selected_doc_keys)
        after = check_source_stat(source_path, shard, prefix='')
        if after != before:
            raise RuntimeError(f'parquet changed during scan: {source_path}')
        jina_scanned.append({'path': str(source_path.resolve()), 'rows_read': rows_used,
                             'stat_before': before, 'stat_after': after,
                             'metadata_sha256': shard.get('metadata_sha256')})
        compacted = [compact_query_run(
            run, run_id=f"jina-{shard_no}-{run['document_ordinal']}-{run['row_start']}",
            shard=shard_no) for run in picked]
        query_runs.extend(compacted)
        checkpoint_payload = {
            'shard': shard_no, 'path': str(source_path.resolve()), 'rows_read': rows_used,
            'stat_before': before, 'stat_after': after,
            'metadata_sha256': shard.get('metadata_sha256'),
            'selected_rows_in_shard': len(local_targets),
            'selected_family_run_count': len(compacted),
            'query_run_metadata_sha256': hashlib.sha256(json.dumps(
                [{'run_id': r['run_id'], 'family_key': bytes(r['family_key']).hex(),
                  'token_stream_sha256': r['token_stream_sha256'],
                  'valid': r['valid'], 'boundary_complete': r['boundary_complete'],
                  'token_count': r['token_count'], 'selected_rows': r['selected_rows']}
                 for r in compacted], sort_keys=True, separators=(',', ':')).encode()).hexdigest(),
        }
        checkpoint = out / 'jina-shard-checkpoints' / f'jina-pile-{shard_no}.json'
        temporary = checkpoint.with_suffix('.json.tmp')
        temporary.write_text(json.dumps(checkpoint_payload, separators=(',', ':')) + '\n')
        os.replace(temporary, checkpoint)
        found_query_family_keys.update(bytes(run['family_key']) for run in compacted)
        del picked, compacted, runs
        query_coverage['covered_row_count'] += coverage['covered_row_count']
        query_coverage['missing_rows'].extend(current_offset + x for x in coverage['missing_rows'])
        current_offset += rows_used
        gc.collect()
    query_coverage['covered_family_key_count'] = len(selected_doc_keys & found_query_family_keys)
    query_coverage['missing_family_keys'] = sorted(k.hex() for k in selected_doc_keys - found_query_family_keys)

    query_digests = {run['run_id']: run['token_stream_sha256']
                     for run in query_runs if run['valid'] and run['boundary_complete']}
    by_digest: dict[str, list[str]] = {}
    for run_id, digest in query_digests.items():
        by_digest.setdefault(digest, []).append(run_id)
    matches: dict[str, list[dict]] = {run['run_id']: [] for run in query_runs}
    checkpoint_dir = out / 'minilm-shard-checkpoints'
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    shard_groups = [m_sources[i::4] for i in range(4)]
    minilm_scanned = []
    with ProcessPoolExecutor(max_workers=4,
                             mp_context=multiprocessing.get_context('spawn')) as pool:
        futures = [pool.submit(scan_minilm_shard_group, group,
                               str(MINILM_ROOT / 'family-keys.v16.npy'), by_digest,
                               str(checkpoint_dir)) for group in shard_groups if group]
        for future in as_completed(futures):
            minilm_scanned.extend(future.result())
    for source_result in minilm_scanned:
        for query_id, shard_hits in source_result['matches'].items():
            matches[query_id].extend(shard_hits)

    outputs = []
    protected_family_keys = []
    for run in query_runs:
        run_id = run['run_id']
        hit = matches[run_id]
        for row in hit:
            protected_family_keys.append(bytes.fromhex(row['family_key_hex']))
        outputs.append({'run_id': run_id,
                        'jina_family_key_hex': bytes(run['family_key']).hex(),
                        'jina_shard': run['shard'],
                        'jina_document_ordinal': int(run['document_ordinal']),
                        'jina_row_start': int(run['row_start']),
                        'jina_row_stop': int(run['row_stop']),
                        'selected_source_rows': run['selected_rows'],
                        'jina_reconstruction_valid': bool(run['valid']),
                        'complete_document_boundary': bool(run['boundary_complete']),
                        'token_count': run['token_count'],
                        'token_stream_sha256': query_digests.get(run_id),
                        'minilm_exact_document_matches': hit})
    arr = np.asarray(sorted(set(protected_family_keys)), dtype='V16')
    arrpath = out / 'shared-prior-minilm-pile-protected-family-keys.v16.npy'
    np.save(arrpath, arr, allow_pickle=False)
    tokenizer_snapshot = Path('/data/hf/hub/models--bert-base-uncased/refs/main').read_text().strip()
    tokenizer_dir = Path('/data/hf/hub/models--bert-base-uncased/snapshots') / tokenizer_snapshot
    tokenizer_files = [{'path': str(p), 'sha256': sha(p)} for p in
                       (tokenizer_dir / 'tokenizer.json', tokenizer_dir / 'tokenizer_config.json',
                        tokenizer_dir / 'vocab.txt')]
    summary = final_summary(outputs, query_runs, query_coverage, minilm_scanned, len(m_sources))
    receipt = {
        'schema': 'benchmark-shared-prior-pile-document-token-bridge-v6',
        **summary,
        'checks': {'chunk_embeddings_opened': False, 'query_vectors_opened': False,
                   'scores_or_outcomes_opened': False, 'source_chunk_metadata_opened': True},
        'chunker': {'code_path': '/home/enjalot/code/latent-data-modal/chunker.py',
                    'code_sha256': sha(Path('/home/enjalot/code/latent-data-modal/chunker.py')),
                    'config_path': '/home/enjalot/code/latent-data-modal/config.py',
                    'config_sha256': sha(Path('/home/enjalot/code/latent-data-modal/config.py')),
                    'registered_chunk_contracts': {'jina': {'chunk_size': 500, 'overlap': 50},
                                                   'minilm': {'chunk_size': 120, 'overlap': 12}},
                    'historical_per_file_producer_revision_bound': False,
                    'reconstruction': 'chunk token IDs; append each later chunk after registered overlap; validate adjacent overlap equality, sequential chunk_index, chunk_token_count and complete run boundaries',
                    'tokenizer_model_id': 'bert-base-uncased',
                    'tokenizer_snapshot': tokenizer_snapshot,
                    'tokenizer_snapshot_pinned_in_historical_producer': False,
                    'current_cached_tokenizer_files': tokenizer_files,
                    'interpretation': 'Exact reconstructed token-ID equality is observed; the producer used the same unpinned model ID, so semantic equality is conditional on it resolving to the same vocabulary revision.'},
        'source_receipts': [{'path': str(jrec_path), 'sha256': sha(jrec_path)},
                            {'path': str(mrec_path), 'sha256': sha(mrec_path)}],
        'selected_historical_source_row_count': int(len(selected_pile)),
        'selected_historical_family_count': len(selected_doc_keys),
        'query_selector_coverage': query_coverage,
        'candidate_metadata_scan': {'source_files_scanned': len(minilm_scanned),
                                    'source_file_count': len(m_sources),
                                    'rows_read': sum(x['rows_read'] for x in minilm_scanned),
                                    'source_files': minilm_scanned},
        'jina_metadata_scan': {'source_files_scanned': len(jina_scanned),
                               'source_file_count': len(j_sources),
                               'rows_read': sum(x['rows_read'] for x in jina_scanned),
                               'source_files': jina_scanned},
        'selector_bindings': [{'path': str(p.resolve()), 'sha256': sha(p)}
                              for p in (r0037_path, eval_common_path, r0171_path)],
        'source_bindings': [{'path': str(Path(x['path']).resolve()), 'rows_used': int(x['rows_used']),
                             'metadata_sha256': x.get('metadata_sha256')}
                            for x in j_sources] +
                           [{'path': str(Path(x['parquet_path']).resolve()),
                             'rows': int(x['parquet_rows']),
                             'metadata_sha256': x.get('parquet_metadata_sha256')}
                            for x in m_sources],
        'reconstructed_query_run_count': len(query_runs),
        'reconstructed_query_unique_family_count': summary['query_family_count'],
        'exact_cross_chunker_token_stream_matches': sum(bool(x['minilm_exact_document_matches']) for x in outputs),
        'unmatched_or_unverified_families': [x['jina_family_key_hex'] for x in outputs
                                              if not x['jina_reconstruction_valid'] or
                                              not x['complete_document_boundary'] or
                                              not x['minilm_exact_document_matches']],
        'protected_minilm_family_keys': {'path': str(arrpath), 'rows': int(len(arr)), 'dtype': str(arr.dtype), 'sha256': sha(arrpath)},
        'families': outputs,
        'limitations': ['Exact token-ID matches are conditional on the unpinned historical bert-base-uncased tokenizer resolving to the same vocabulary; the resolved current tokenizer snapshot and files are bound for inspection.', 'A run ending at EOF with a full-size last chunk is conservatively incomplete.', 'Every selected source row and family key must be covered; repeated family keys retain every touched run.', 'The scan compares all registered MiniLM Pile metadata shards; source identity beyond the bound Pile rows is not inferred.'],
    }
    receipt_path = out / 'receipt.json'
    receipt_path.write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps({'receipt_path': str(receipt_path), 'status': receipt['status'],
                      'families': len(outputs), 'full_matches': receipt['exact_cross_chunker_token_stream_matches'],
                      'minilm_keys': len(arr), 'receipt_sha256': sha(receipt_path)}, indent=2))


if __name__ == '__main__':
    main()
