"""Union registered FineWeb/RPJ/Pile heldout families into MiniLM key space.

Reads identity sidecars and only selected source metadata columns. It never
opens embedding payloads, coordinates, or test outcomes.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq


ROOT = Path('/data2/latent-basemap-research/benchmark-20261019')


def sha(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(8 << 20), b''):
            h.update(b)
    return h.hexdigest()


def v16(value: str) -> np.void:
    return np.void(hashlib.blake2b(value.encode('utf-8'), digest_size=16).digest())


def selectors_from_registry(registry: dict) -> np.ndarray:
    result = []
    for item in registry['selectors']:
        p = Path(item['path'])
        if sha(p) != item['sha256']:
            raise ValueError(f"selector digest changed: {p}")
        values = np.load(p, mmap_mode='r', allow_pickle=False).astype(np.int64, copy=False)
        result.append(values)
    return np.unique(np.concatenate(result)) if result else np.empty(0, dtype=np.int64)


def reencode_multilingual_rows(rows: np.ndarray, receipt: dict,
                               minilm_receipt: dict) -> tuple[list[np.void], dict]:
    """Map selected Jina 500-token source rows to MiniLM family-key values."""
    mapped: list[np.void] = []
    counts: dict[str, dict[str, int]] = {}
    pile_by_name = {Path(x['parquet_path']).name: i for i, x in enumerate(
        s for s in minilm_receipt['sources'] if s['corpus'] == 'pile')}
    for corpus, block_name, field in (
        ('fineweb', 'en-fineweb-edu', 'url'),
        ('redpajama', 'en-redpajama', 'doc_id'),
        ('pile', 'en-pile', 'chunk_index'),
    ):
        block = next(x for x in receipt['blocks'] if x['block'] == block_name)
        lo, hi = int(block['global_start']), int(block['global_stop'])
        selected = np.sort(rows[(rows >= lo) & (rows < hi)] - lo)
        counts[corpus] = {'selected_rows': len(selected), 'mapped_rows': 0, 'unmapped_rows': 0}
        if not len(selected):
            continue
        file_start = 0
        for source in block['parquet_sources']:
            used = int(source['rows_used'])
            local = selected[(selected >= file_start) & (selected < file_start + used)] - file_start
            base = file_start
            file_start += used
            if not len(local):
                continue
            path = Path(source['path'])
            if corpus == 'pile':
                if path.name not in pile_by_name:
                    # This is an explicit non-joinable source-shard gap.
                    counts[corpus]['unmapped_rows'] += int(len(local))
                    continue
                target_shard = pile_by_name[path.name]
            targets = set(map(int, local))
            found: dict[int, np.void] = {}
            offset = run = 0
            pf = pq.ParquetFile(path)
            for batch in pf.iter_batches(columns=[field], batch_size=65_536):
                vals = batch.column(0).to_pylist()
                for value in vals:
                    if offset in targets:
                        if corpus == 'pile':
                            found[offset] = v16(f'{target_shard}:{run}')
                        else:
                            if value is None or not str(value):
                                raise ValueError(f'missing identity at {path}:{offset}')
                            found[offset] = v16(str(value))
                    if corpus == 'pile' and int(value) == 0:
                        run += 1
                    offset += 1
                    if offset > int(local[-1]):
                        break
                if offset > int(local[-1]):
                    break
            if len(found) != len(targets):
                raise ValueError(f'incomplete metadata rows in {path}: {len(found)}/{len(targets)}')
            mapped.extend(found[int(i)] for i in local)
            counts[corpus]['mapped_rows'] += int(len(found))
    return mapped, counts


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output-keys', required=True)
    p.add_argument('--receipt', required=True)
    args = p.parse_args()
    ds = ROOT / 'datasets'
    fw = ds / 'jina-fineweb-en' / 'identity'
    jm = ds / 'jina-multilingual' / 'identity'
    mm = ds / 'minilm-mix' / 'identity'

    # The FineWeb selectors already carry MiniLM's raw URL-key encoding.
    registry = json.loads((fw / 'prior-protected-role-registry.json').read_text())
    fw_rows = selectors_from_registry(registry)
    fw_family_path = fw / 'family-keys.v16.npy'
    fw_families = np.load(fw_family_path, mmap_mode='r', allow_pickle=False)
    if fw_rows.size and int(fw_rows.max()) >= len(fw_families):
        raise ValueError('FineWeb selector exceeds registered family sidecar')
    fw_keys = np.unique(fw_families[fw_rows])

    # Convert shared English/RPJ/Pile source identities from the multilingual
    # selector using source metadata, never from its namespaced hash alone.
    jm_common_rows = np.load(jm / 'protected-eval-common-rows.i64.npy', mmap_mode='r', allow_pickle=False).astype(np.int64)
    jm_r0037_rows = np.load(jm / 'r0037-protected-source-rows.u64.npy', mmap_mode='r', allow_pickle=False).astype(np.int64)
    jm_receipt = json.loads((jm / 'family-identity-receipt-v3.json').read_text())
    mm_receipt = json.loads((mm / 'family-identity-receipt.json').read_text())
    jm_common_keys, jm_common_counts = reencode_multilingual_rows(jm_common_rows, jm_receipt, mm_receipt)
    jm_r0037_keys, jm_r0037_counts = reencode_multilingual_rows(jm_r0037_rows, jm_receipt, mm_receipt)

    # MiniLM's prior validation/test rows and shard-37 external families remain
    # registered in their own key space. R0037 re-encoded keys supplement them.
    mm_families = np.load(mm / 'family-keys.v16.npy', mmap_mode='r', allow_pickle=False)
    mm_prior_rows = np.load(mm / 'prior-protected-rows.i64.npy', mmap_mode='r', allow_pickle=False).astype(np.int64)
    if mm_prior_rows.size and int(mm_prior_rows.max()) >= len(mm_families):
        raise ValueError('MiniLM prior selector exceeds family sidecar')
    shard37 = np.load(mm / 'shard37-protected-url-families.v16.npy', mmap_mode='r', allow_pickle=False)
    r0037 = np.load(mm / 'r0037-family-keys-minilm-encoding-v3.v16.npy', mmap_mode='r', allow_pickle=False)
    keys = np.unique(np.concatenate([fw_keys, np.asarray(jm_common_keys, dtype='V16'),
                                     np.asarray(jm_r0037_keys, dtype='V16'),
                                     mm_families[mm_prior_rows], shard37, r0037]))
    out = Path(args.output_keys)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open('wb') as f:
        np.save(f, keys, allow_pickle=False)
    receipt = {
        'schema': 'benchmark-text-shared-family-protection-union-v1',
        'status': 'verified_with_source_gap',
        'output': {'path': str(out), 'sha256': sha(out), 'rows': len(keys), 'dtype': 'V16'},
        'inputs': {
            'jina_fineweb_prior_registry': {'path': str(fw / 'prior-protected-role-registry.json'),
                'sha256': sha(fw / 'prior-protected-role-registry.json'), 'source_selector_rows': int(len(fw_rows)),
                'unique_family_keys': int(len(fw_keys))},
            'jina_multilingual_prior_selectors': {'paths': [str(jm / 'protected-eval-common-rows.i64.npy'),
                str(jm / 'r0037-protected-source-rows.u64.npy')],
                'protected_eval_common_reencoded_by_corpus': jm_common_counts,
                'r0037_reencoded_by_corpus': jm_r0037_counts,
                'source_identity_receipt': {'path': str(jm / 'family-identity-receipt-v3.json'),
                    'sha256': sha(jm / 'family-identity-receipt-v3.json')}},
            'minilm_prior_rows': {'path': str(mm / 'prior-protected-rows.i64.npy'),
                'sha256': sha(mm / 'prior-protected-rows.i64.npy'), 'rows': int(len(mm_prior_rows))},
            'minilm_shard37_family_keys': {'path': str(mm / 'shard37-protected-url-families.v16.npy'),
                'sha256': sha(mm / 'shard37-protected-url-families.v16.npy'), 'keys': int(len(shard37))},
            'minilm_r0037_family_keys': {'path': str(mm / 'r0037-family-keys-minilm-encoding-v3.v16.npy'),
                'sha256': sha(mm / 'r0037-family-keys-minilm-encoding-v3.v16.npy'), 'keys': int(len(r0037))},
        },
        'policy': 'Union only verified canonical source family identities across FineWeb, RedPajama and same-shard Pile; no semantic text matching. Existing dataset-local protected selectors remain independently registered.',
        'limitations': ['1,456 R0037 Pile query rows and 2,203 eval-common Pile selectors have no joinable same-source shard in MiniLM; this does not establish absence of their documents or text elsewhere.',
                        'Other Jina multilingual non-English blocks have no shared source namespace in MiniLM and are not mapped.'],
        'checks': {'embedding_values_opened': False, 'sealed_vectors_opened': False,
                   'coordinates_or_scores_opened': False, 'outcomes_read': False,
                   'metadata_columns_read': ['url', 'doc_id', 'chunk_index']},
    }
    Path(args.receipt).write_text(json.dumps(receipt, indent=2, sort_keys=True) + '\n')


if __name__ == '__main__':
    main()
