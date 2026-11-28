"""Stream NumPy checkpoint storage through Torch's tensor archive.

Loading reconstructs the original writable ndarray dtype/shape. This avoids
pickling large arrays into an additional in-memory byte string. Model state,
array values, and consumer-facing Python types are unchanged.
"""
import numpy as np
import torch


def restore_array(storage, dtype, shape):
    return storage.numpy().view(np.dtype(dtype)).reshape(shape)


class ArrayStorage:
    def __init__(self, value):
        if value.dtype.hasobject:
            raise TypeError('Object arrays are not checkpoint data')
        self.value = np.ascontiguousarray(value)
        self.shape = value.shape

    def __reduce__(self):
        raw = torch.from_numpy(self.value.reshape(-1).view(np.uint8))
        return restore_array, (raw, self.value.dtype.str, self.shape)


def stream_arrays(value):
    if isinstance(value, np.ndarray):
        return ArrayStorage(value)
    if isinstance(value, dict):
        return {key: stream_arrays(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return tuple(stream_arrays(item) for item in value)
    if isinstance(value, list):
        return [stream_arrays(item) for item in value]
    return value
