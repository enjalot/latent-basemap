"""Lossless, deterministic bootstrap storage; no changes to inference."""
import gzip
import hashlib
import io
from pathlib import Path
import numpy as np


def payload(array):
    stream = io.BytesIO()
    np.save(stream, array, allow_pickle=False)
    return stream.getvalue()


def digest(data):
    return hashlib.sha256(data).hexdigest()


def decode(blob, record):
    assert len(blob) == record['compressed_bytes']
    assert digest(blob) == record['compressed_sha256'], 'compressed checksum'
    raw = gzip.decompress(blob)
    assert len(raw) == record['raw_npy_bytes']
    assert digest(raw) == record['raw_npy_sha256'], 'NPY checksum'
    array = np.load(io.BytesIO(raw), allow_pickle=False)
    assert list(array.shape) == record['shape'] and array.dtype.str == record['dtype']
    assert digest(memoryview(np.ascontiguousarray(array)).cast('B')) == record['raw_array_sha256']
    return array


def encode(array):
    raw = payload(array)
    blob = gzip.compress(raw, compresslevel=6, mtime=0)
    record = dict(format='gzip-compressed-npy', compression_level=6,
                  raw_npy_sha256=digest(raw), compressed_sha256=digest(blob),
                  raw_array_sha256=digest(memoryview(np.ascontiguousarray(array)).cast('B')),
                  raw_npy_bytes=len(raw), compressed_bytes=len(blob),
                  shape=list(array.shape), dtype=array.dtype.str)
    recovered = decode(blob, record)
    np.testing.assert_array_equal(np.ascontiguousarray(recovered).view(np.uint8), np.ascontiguousarray(array).view(np.uint8))
    return blob, record


def save(path, array):
    path = Path(str(path)+'.gz')
    blob, record = encode(array)
    with path.open('xb') as stream:
        stream.write(blob)
    assert path.read_bytes() == blob
    return dict(filename=path.name, **record)


def load(inputs, folder, record):
    storage = record['inference']['bootstrap_storage']
    assert storage['filename'] == 'paired-bootstrap-delta.f64.npy.gz'
    path = folder/storage['filename']
    inputs.bind(path, record['files'][path.name])
    assert record['files'][path.name] == storage['compressed_sha256']
    assert record['inference']['bootstrap_sha256'] == storage['raw_npy_sha256']
    return decode(path.read_bytes(), storage)
