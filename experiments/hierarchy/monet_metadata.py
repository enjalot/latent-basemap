"""Compact full-corpus identity/family metadata without another embedding copy."""
import gc
import os
from pathlib import Path
import time
import numpy as np
from hierarchy_common import H, read, write, now, sha, checked, guard

OUT = H / 'monet-identity-metadata-v1'
D = Path('/data2/monet')
N = 103816750
SPLIT = 19344847
SOURCES = ['cc12m', 'commoncatalog-cc-by', 'coyo', 'diffusion-aesthetic-4k',
           'laion', 'megalith10m', 'synthetic-flux-klein', 'synthetic-flux-schnell', 'synthetic-z-image']


def check():
    guard(float(os.environ['HIERARCHY_STUDY_DEADLINE']))


def hex_value(value):
    # Missing family metadata is not one giant shared family.
    if isinstance(value, str) and len(value) == 16 and all(c in '0123456789abcdefABCDEF' for c in value):
        return int(value, 16), True
    return 0, False


def run():
    started = time.monotonic(); plan = read(H / 'monet-identity-metadata-intent-v1.json')
    write(OUT / 'contract.json', plan)
    arrays = {}
    for name, dtype in [('cluster.u64.npy', np.uint64), ('cluster-valid.bool.npy', np.bool_),
                        ('id-prefix.u16.npy', np.uint16), ('id-value.u64.npy', np.uint64),
                        ('id-valid.bool.npy', np.bool_), ('source.u8.npy', np.uint8)]:
        arrays[name] = np.lib.format.open_memmap(OUT / name, mode='w+', dtype=dtype, shape=(N,))
    records = []
    for part, offset, count in [('pool-20m', 0, SPLIT), ('pool-complement-88m', SPLIT, N-SPLIT)]:
        for kind in ['sscd_cluster_id', 'id', 'source']:
            check(); path = D / part / f'{kind}.npy'; checked(path, plan['input_sha256'][str(path)])
            # These existing local complement arrays use NumPy's object encoding.
            # Only one field is materialized at a time, under the RSS guard.
            raw = np.load(path, allow_pickle=True)
            assert raw.shape == (count,)
            valid_count = 0; invalid_examples = set(); t = time.monotonic()
            for begin in range(0, count, 262144):
                check(); end = min(begin+262144, count); lo, hi = offset+begin, offset+end
                block = raw[begin:end]
                if kind == 'sscd_cluster_id':
                    pairs = [hex_value(v) for v in block]
                    values = np.fromiter((p[0] for p in pairs), np.uint64, count=len(block))
                    valid = np.fromiter((p[1] for p in pairs), np.bool_, count=len(block))
                    arrays['cluster.u64.npy'][lo:hi] = values
                    arrays['cluster-valid.bool.npy'][lo:hi] = valid
                    # Replay uniformly spaced witnesses against the original string.
                    for j in range(0, len(block), 4096):
                        if valid[j]: assert f'{int(values[j]):016x}' == str(block[j]).lower()
                elif kind == 'id':
                    prefixes = np.zeros(len(block), np.uint16); values = np.zeros(len(block), np.uint64)
                    valid = np.zeros(len(block), np.bool_)
                    for j, v in enumerate(block):
                        if isinstance(v, str) and len(v) == 20 and v[3] == '_' and v[:3].isascii() and v[:3].isdigit():
                            value, ok = hex_value(v[4:])
                            if ok:
                                prefixes[j] = int(v[:3]); values[j] = value; valid[j] = True
                    arrays['id-prefix.u16.npy'][lo:hi] = prefixes
                    arrays['id-value.u64.npy'][lo:hi] = values
                    arrays['id-valid.bool.npy'][lo:hi] = valid
                    for j in range(0, len(block), 4096):
                        if valid[j]: assert f'{int(prefixes[j]):03d}_{int(values[j]):016x}' == str(block[j]).lower()
                else:
                    values = np.full(len(block), 255, np.uint8)
                    for code, source in enumerate(SOURCES): values[block == source] = code
                    valid = values < len(SOURCES)
                    arrays['source.u8.npy'][lo:hi] = values
                    for j in range(0, len(block), 4096):
                        if valid[j]: assert SOURCES[values[j]] == block[j]
                valid_count += int(valid.sum())
                if not valid.all() and len(invalid_examples) < 8:
                    invalid_examples.update(str(v) for v in block[~valid][:8])
                write(OUT / 'progress.json', {'status': 'compacting_existing_metadata', 'utc': now(),
                      'part': part, 'field': kind, 'rows': end, 'total': count,
                      'seconds_field': time.monotonic()-t})
            records.append({'part': part, 'field': kind, 'rows': count, 'valid_rows': valid_count,
                            'invalid_rows': count-valid_count, 'invalid_examples': sorted(invalid_examples)[:8],
                            'seconds': time.monotonic()-t, 'source_sha256': plan['input_sha256'][str(path)]})
            del raw, block; gc.collect()
    for a in arrays.values(): a.flush()
    write(OUT / 'summary.json', {'status': 'complete', 'utc': now(), 'seconds': time.monotonic()-started,
          'rows': N, 'pool_boundary': SPLIT, 'source_names': SOURCES, 'records': records,
          'files': {name: sha(OUT / name) for name in arrays},
          'stored_bytes': sum((OUT / name).stat().st_size for name in arrays),
          'identity_encoding': 'Exact three-digit prefix and64-bit hexadecimal suffix, with separate validity flag.',
          'family_encoding': '64-bit hexadecimal SSCD cluster ID, with separate validity flag; missing values never merge.',
          'scope': 'Metadata conversion only. Query/fit split and embedding joins still require qualification.',
          'final_test_queries_scored': False})


if __name__ == '__main__':
    run()
