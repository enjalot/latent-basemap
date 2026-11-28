"""Stream source-cast/row-normalized candidates while evicting mapped pages."""
import mmap
from pathlib import Path
import numpy as np
from common import guard
from evaluation_panels import digests


def stream(spec, rows, destination, progress=None, batch=8192):
    rows = np.asarray(rows)
    shards = spec['shards']
    ends = np.cumsum([s['shape'][0] for s in shards])
    starts = ends-np.asarray([s['shape'][0] for s in shards])
    assert rows.min() >= 0 and rows.max() < ends[-1]
    group = np.searchsorted(ends, rows, side='right')
    target = np.lib.format.open_memmap(destination, mode='w+', dtype=np.float32,
                                      shape=(len(rows), shards[0]['shape'][1]))
    lengths = np.empty(len(rows), np.float32)
    hashes = np.empty(len(rows), 'V16')
    done, max_block_bytes = 0, 0
    for k in np.unique(group):
        guard()
        header = shards[k]
        path = Path(header['path'])
        st = path.stat()
        assert (st.st_size, st.st_ino, st.st_mtime_ns) == (header['bytes'], header['inode'], header['mtime_ns'])
        raw = np.memmap(path, mode='r', offset=header['offset'], shape=tuple(header['shape']),
                        dtype=header['dtype'], order='F' if header['fortran'] else 'C')
        positions = np.flatnonzero(group == k)
        for begin in range(0, len(positions), batch):
            guard()
            selected = positions[begin:begin+batch]
            block = np.array(raw[rows[selected]-starts[k]], dtype=np.float32, order='C', copy=True)
            raw._mmap.madvise(mmap.MADV_DONTNEED)
            norm = np.linalg.norm(block, axis=1, keepdims=True)
            assert np.isfinite(block).all() and np.all(norm > 0)
            lengths[selected] = norm[:, 0]
            block /= norm
            hashes[selected] = digests(block)
            target[selected] = block
            target.flush()
            target._mmap.madvise(mmap.MADV_DONTNEED)
            max_block_bytes = max(max_block_bytes, int(block.nbytes+norm.nbytes))
            done += len(selected)
            if progress:
                progress(done, len(rows))
        del raw
    target.flush()
    target._mmap.madvise(mmap.MADV_DONTNEED)
    del target
    assert done == len(rows)
    return group.astype(np.uint16), hashes, np.quantile(lengths, [0, .01, .5, .99, 1]).tolist(), {
        'rows': done, 'batch_rows': batch, 'largest_normalization_block_bytes': max_block_bytes,
        'input_and_output_mapped_pages_evicted_each_batch': True,
        'normalization': 'Same source castFP32, contiguous row normFP32, row division as original gather'}


def fixture(folder):
    from training_panels import gather
    folder = Path(folder)
    folder.mkdir(exist_ok=False)
    rng = np.random.default_rng(202610182110)
    shards = []
    for i, (n, dtype, fortran) in enumerate([(127, 'float16', False), (119, 'float32', False), (131, 'float32', True)]):
        data = rng.normal(size=(n, 11)).astype(dtype)
        if fortran:
            data = np.asfortranarray(data)
        path = folder/f'source-{i}.npy'
        np.save(path, data)
        with path.open('rb') as f:
            assert np.lib.format.read_magic(f) == (1, 0)
            shape, order, dt = np.lib.format.read_array_header_1_0(f)
            offset = f.tell()
        st = path.stat()
        shards.append({'path': str(path), 'shape': list(shape), 'dtype': str(dt), 'fortran': order,
                       'offset': offset, 'bytes': st.st_size, 'inode': st.st_ino, 'mtime_ns': st.st_mtime_ns})
    spec = {'shards': shards}
    rows = rng.integers(0, 377, size=211, dtype=np.uint32)
    expected, labels, norms = gather(spec, rows)
    checks = []
    for batch in [1, 17, 128]:
        destination = folder/f'normalized-{batch}.npy'
        actual_labels, hashes, norm_stats, record = stream(spec, rows, destination, batch=batch)
        np.testing.assert_array_equal(np.load(destination), expected)
        np.testing.assert_array_equal(actual_labels, labels)
        np.testing.assert_array_equal(hashes, digests(expected))
        np.testing.assert_array_equal(norm_stats, norms)
        checks.append(record)
    return {'status': 'passed', 'fixture_rows': len(rows), 'source_dtypes': ['float16', 'float32'],
            'C_and_Fortran_sources': True, 'normalization_shard_hash_and_norm_quantiles_bit_exact': True,
            'batch_checks': checks}
