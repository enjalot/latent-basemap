import hashlib
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

ROOT = Path('/data2/latent-basemap-research/benchmark-20261019')
IDENT = ROOT / 'datasets/jina-multilingual/identity'


def _v16(value: str) -> bytes:
    return hashlib.blake2b(value.encode('utf-8'), digest_size=16).digest()


def _read_family_value(receipt, block_name, global_row, field):
    block = next(x for x in receipt['blocks'] if x['block'] == block_name)
    offset = int(global_row) - int(block['global_start'])
    for source in block['parquet_sources']:
        used = int(source['rows_used'])
        if offset >= used:
            offset -= used
            continue
        pf = pq.ParquetFile(source['path'])
        for batch in pf.iter_batches(columns=[field], batch_size=4096):
            values = batch.column(0).to_pylist()
            if offset < len(values):
                return values[offset]
            offset -= len(values)
        raise AssertionError('registered row missing from source parquet')
    raise AssertionError('registered row out of block bounds')


def test_raw_family_hash_differs_from_jina_namespaced_key():
    value = 'https://example.test/document'
    assert _v16(value) != _v16(f'en-fineweb-edu:{value}')
    value = '2014-15/0000/en_head.json.gz/42'
    assert _v16(value) != _v16(f'en-redpajama:{value}')


def test_current_fineweb_and_rpj_protected_rows_translate_into_local_key_space():
    receipt = __import__('json').loads((IDENT / 'family-identity-receipt-v3.json').read_text())
    family = np.load(IDENT / 'family-keys.v16.v3.npy', mmap_mode='r', allow_pickle=False)
    protected = np.load(IDENT / 'protected-eval-common-rows.i64.npy', mmap_mode='r', allow_pickle=False)
    union = np.load(ROOT / 'datasets/minilm-mix/identity/shared-text-protected-family-keys-v2.v16.npy', mmap_mode='r', allow_pickle=False)
    union_set = set(map(bytes, union))
    for block, lo, field in (
        ('en-fineweb-edu', 0, 'url'),
        ('en-redpajama', 5_000_000, 'doc_id'),
    ):
        row = int(protected[(protected >= lo) & (protected < lo + 5_000_000)][0])
        value = _read_family_value(receipt, block, row, field)
        raw_key = _v16(str(value))
        local_key = _v16(f'{block}:{value}')
        assert raw_key in union_set
        assert raw_key != local_key
        assert bytes(family[row]) == local_key
