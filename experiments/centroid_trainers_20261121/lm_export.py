"""Read an IVF_PQ index's PQ codebook from its auxiliary.idx (copied from lance_maps_20261119/lm.py export(), which
found the layout by decoding: the tensor is labelled (256, dim) but laid out sub-vector major (M, 256, dim / M))."""
import json

import numpy as np


def _pb_tensor(buf):
    b = bytes(buf); i = 0; out = {}

    def varint():
        nonlocal i
        v = 0; sh = 0
        while True:
            x = b[i]; i += 1; v |= (x & 0x7f) << sh; sh += 7
            if not x & 0x80:
                return v
    while i < len(b):
        key = varint(); f, wt = key >> 3, key & 7
        if wt == 0:
            out[f] = varint()
        elif wt == 2:
            ln = varint(); out.setdefault(f, []).append(b[i:i + ln]); i += ln
        else:
            raise ValueError(wt)
    return out.get(1, 0), out[3][0]


def codebook(reader, seg):
    M = seg['sub_index']['num_sub_vectors']
    meta = json.loads(json.loads(reader.metadata().schema.metadata[b'storage_metadata'].decode())[0]); dt, data = _pb_tensor(reader.read_global_buffer(meta['codebook_position']))
    dtype = {0: np.uint8, 1: np.float16, 2: np.float32, 3: np.float64}.get(dt, np.float32)
    cb = np.frombuffer(data, dtype).astype(np.float32).reshape(M, 256, -1).copy(); assert np.isfinite(cb).all(); return cb
